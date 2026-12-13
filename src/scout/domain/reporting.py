"""Grounded insight validation, template fallback, and JSON/Markdown export."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from scout.schemas import (
    EmployerStat,
    GroundedInsight,
    HiringRequest,
    MarketBrief,
    NarrativeDraft,
    NarrativeInsight,
    RecencyStats,
    RunNotes,
    SalaryStats,
    SkillStat,
)


def dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    """Deduplicate non-empty strings while preserving first-seen order."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            ordered.append(cleaned)
    return ordered


def validate_insights(
    insights: Sequence[NarrativeInsight],
    metric_registry: Mapping[str, Mapping[str, Any]],
) -> tuple[list[GroundedInsight], list[str]]:
    """Reject insights citing unknown metric keys; attach n, confidence, and IDs."""
    accepted: list[GroundedInsight] = []
    rejected_keys: list[str] = []

    for insight in insights:
        entry = metric_registry.get(insight.metric_key)
        if entry is None:
            rejected_keys.append(insight.metric_key)
            continue
        accepted.append(
            GroundedInsight(
                text=insight.text,
                metric_key=insight.metric_key,
                n=int(entry["n"]),
                confidence=entry["confidence"],
                posting_ids=list(entry.get("posting_ids") or []),
            )
        )

    return accepted, rejected_keys


def build_template_narrative(
    analysis: Mapping[str, Any],
    request: HiringRequest | None,
) -> NarrativeDraft:
    """Deterministic template narrative used when both Gemini and Groq fail."""
    role = request.role if request else "Target role"
    location = request.location if request else "target location"
    relevant_count = int(analysis.get("relevant_count") or 0)
    outlook_label = str(analysis.get("outlook_label") or "Competitive")
    full_descs = int(analysis.get("full_descriptions_analysed") or 0)
    registry = analysis.get("metric_registry") or {}

    if relevant_count == 0:
        return NarrativeDraft(
            outlook_reason=(
                f"Rated {outlook_label} by default because 0 relevant postings were available."
            ),
            executive_summary=(
                f"No relevant postings were found for {role} in {location}; "
                "no market statistics can be computed."
            ),
            insights=[
                NarrativeInsight(
                    text="Zero relevant postings matched after deduplication and filtering.",
                    metric_key="demand.relevant_count",
                )
            ]
            if "demand.relevant_count" in registry
            else [],
        )

    insights: list[NarrativeInsight] = []
    if "demand.relevant_count" in registry:
        insights.append(
            NarrativeInsight(
                text=f"Analysed {relevant_count} relevant posting(s) for {role} in {location}.",
                metric_key="demand.relevant_count",
            )
        )
    if "skills.top_1" in registry:
        insights.append(
            NarrativeInsight(
                text=f"Most frequent skill across {full_descs} full description(s): {registry['skills.top_1']['value']}.",
                metric_key="skills.top_1",
            )
        )
    if "salary.median" in registry:
        insights.append(
            NarrativeInsight(
                text=f"Verified annual median pay is {registry['salary.median']['value']}.",
                metric_key="salary.median",
            )
        )
    if "recency.older_than_stale_days" in registry:
        stale_days = (analysis.get("recency") or {}).get("stale_days", 21)
        insights.append(
            NarrativeInsight(
                text=f"{registry['recency.older_than_stale_days']['value']} dated posting(s) have been open longer than {stale_days} days.",
                metric_key="recency.older_than_stale_days",
            )
        )

    low_note = " (low sample; limited evidence)" if relevant_count < 10 else ""
    return NarrativeDraft(
        outlook_reason=(
            f"Rated {outlook_label} from posting volume, employer breadth, and recency{low_note}."
        ),
        executive_summary=(
            f"Template brief for {role} in {location}: {relevant_count} relevant posting(s) "
            f"analysed{low_note}; outlook is {outlook_label}."
        ),
        insights=insights,
    )


def render_market_brief_markdown(brief: MarketBrief) -> str:
    """Render a MarketBrief into clean, auditable Markdown."""
    role = brief.request.role if brief.request else "Unknown Role"
    location = brief.request.location if brief.request else "Unknown Location"
    country = brief.request.country.upper() if brief.request else "--"

    lines: list[str] = [
        f"# Talent Market Brief: {role} ({location}, {country})",
        "",
        f"Generated: {brief.generated_at}",
        "",
        "## Executive Summary",
        brief.executive_summary,
        "",
        "## Market Outlook",
        f"- **Rating:** {brief.outlook_label} (Confidence: {brief.outlook_confidence})",
        f"- **Scope Note:** {brief.outlook_proxy_disclaimer}",
        f"- **Reason:** {brief.outlook_reason}",
        "",
        "## Demand & Recency",
        f"- **Relevant postings analysed:** {brief.relevant_count} (Confidence: {brief.demand_confidence})",
        f"- **Primary Adzuna total_matches:** {brief.total_matches if brief.total_matches is not None else 'Unavailable'}",
        f"- **Sources:** {brief.sources_breakdown or {}}",
        (
            f"- **Recency (dated={brief.recency.dated_count}, unknown={brief.recency.unknown_date}):** "
            f"<=24h: {brief.recency.last_24h}, <=7d: {brief.recency.last_7d}, "
            f"<={brief.recency.stale_days}d: {brief.recency.within_stale_days}, "
            f">{brief.recency.stale_days}d: {brief.recency.older_than_stale_days} "
            f"({brief.recency.older_than_stale_share * 100:.1f}%)"
        ),
        "",
        "## Top Employers",
    ]

    if brief.top_employers:
        for emp in brief.top_employers:
            lines.append(f"- {emp.employer}: {emp.posting_count}")
    else:
        lines.append("- No named employers available.")

    lines.extend(
        [
            "",
            f"## Top Skills (Full Descriptions Analysed: n={brief.run_notes.full_descriptions_analysed}, Confidence: {brief.skills_confidence})",
        ]
    )
    if brief.top_skills:
        for skill in brief.top_skills:
            lines.append(
                f"- {skill.skill}: {skill.posting_count}/{brief.run_notes.full_descriptions_analysed} ({skill.share_pct}%)"
            )
    else:
        lines.append("- No skills extracted from full descriptions.")

    lines.extend(
        [
            "",
            f"## Annual Compensation (Verified n={brief.salary.sample_size}, Confidence: {brief.salary_confidence})",
            f"- **Disclosure share:** {brief.salary.disclosure_share_pct}% ({brief.salary.sample_size}/{brief.relevant_count})",
        ]
    )
    if brief.salary.sample_size > 0 and brief.salary.median is not None:
        lines.extend(
            [
                f"- **Currency / Period:** {brief.salary.currency} ({brief.salary.period})",
                f"- **Median:** {brief.salary.currency} {brief.salary.median:,.2f}",
                f"- **Middle 50% (P25-P75):** {brief.salary.currency} {brief.salary.p25:,.2f} - {brief.salary.p75:,.2f}",
            ]
        )
    else:
        lines.append("- No verified, positive, single-currency annual salaries available.")

    lines.extend(["", "## Grounded Insights"])
    if brief.insights:
        for insight in brief.insights:
            ids_preview = ", ".join(insight.posting_ids[:5])
            suffix = ", ..." if len(insight.posting_ids) > 5 else ""
            lines.append(
                f"- {insight.text} [`{insight.metric_key}`, n={insight.n}, {insight.confidence}, ids: {ids_preview}{suffix}]"
            )
    else:
        lines.append("- No validated metric-cited insights generated.")

    lines.extend(
        [
            "",
            "## Run Notes",
            f"- **Postings collected / deduped / analysed:** {brief.run_notes.postings_collected} / {brief.run_notes.postings_deduped} / {brief.run_notes.postings_analysed}",
            f"- **Full descriptions analysed / snippets excluded:** {brief.run_notes.full_descriptions_analysed} / {brief.run_notes.snippet_only_excluded}",
            f"- **Truncated descriptions / failed skill batches:** {brief.run_notes.truncated_descriptions} / {brief.run_notes.failed_skill_batches}",
            f"- **Models used:** {brief.run_notes.models_used or ['none']}",
        ]
    )

    lines.append("- **Clarification Q&A:**")
    if brief.run_notes.qa_history:
        for turn in brief.run_notes.qa_history:
            lines.append(f"  - Round {turn.round}: Q={turn.questions} | A={turn.answer}")
    else:
        lines.append("  - None")

    lines.append("- **Assumptions:**")
    if brief.run_notes.assumptions:
        for assumption in brief.run_notes.assumptions:
            lines.append(f"  - {assumption}")
    else:
        lines.append("  - None")

    if brief.run_notes.errors:
        lines.append("- **Errors:**")
        for err in brief.run_notes.errors:
            lines.append(f"  - {err}")

    return "\n".join(lines) + "\n"


def save_market_brief(
    brief: MarketBrief,
    output_dir: Path,
    stem: str,
) -> dict[str, str]:
    """Persist MarketBrief as both JSON and Markdown under output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"

    json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_market_brief_markdown(brief), encoding="utf-8")
    return {"json": str(json_path), "markdown": str(md_path)}


def build_market_brief_model(
    *,
    request: HiringRequest | None,
    analysis: Mapping[str, Any],
    narrative: NarrativeDraft,
    insights: list[GroundedInsight],
    rejected_keys: list[str],
    run_notes: RunNotes,
    generated_at: str,
) -> MarketBrief:
    """Assemble a validated MarketBrief Pydantic instance."""
    return MarketBrief(
        request=request,
        total_matches=analysis.get("total_matches"),
        relevant_count=int(analysis.get("relevant_count") or 0),
        sources_breakdown=dict(analysis.get("sources_breakdown") or {}),
        demand_confidence=analysis["demand_confidence"],
        skills_confidence=analysis["skills_confidence"],
        salary_confidence=analysis["salary_confidence"],
        outlook_rating=analysis["outlook_rating"],
        outlook_confidence=analysis["outlook_confidence"],
        outlook_is_default=bool(analysis.get("outlook_is_default")),
        outlook_label=str(analysis["outlook_label"]),
        outlook_proxy_disclaimer=str(analysis["outlook_proxy_disclaimer"]),
        outlook_reason=narrative.outlook_reason,
        executive_summary=narrative.executive_summary,
        top_skills=[SkillStat(**item) for item in analysis.get("top_skills") or []],
        top_employers=[
            EmployerStat(**item) for item in analysis.get("top_employers") or []
        ],
        recency=RecencyStats(**analysis["recency"]),
        salary=SalaryStats(**analysis["salary"]),
        insights=insights,
        rejected_insight_keys=rejected_keys,
        run_notes=run_notes,
        generated_at=generated_at,
    )
