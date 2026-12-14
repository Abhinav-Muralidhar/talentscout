"""Insight validation, number checking, code summaries, and JSON/Markdown export."""

from collections.abc import Mapping, Sequence
from pathlib import Path
import re
from typing import Any

from scout.schemas import (
    EmployerStat,
    GroundedInsight,
    HiringRequest,
    MarketBrief,
    NarrativeDraft,
    NarrativeInsight,
    PostingSkills,
    RecencyStats,
    Recommendations,
    RunNotes,
    SalaryStats,
    SkillStat,
)

_NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9_])\d[\d,]*(?:\.\d+)?(?![a-zA-Z])")
_STALE_PHRASE_RE = re.compile(r"\bstale\s+(?:days|threshold)\b", re.IGNORECASE)
_INSIGHT_ORDER: tuple[str, ...] = (
    "demand.relevant_count",
    "salary.median",
    "skills.top_1",
    "employers.top_1",
    "recency.older_than_stale_days",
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


def _extract_numbers(text: str) -> list[float]:
    numbers: list[float] = []
    for match in _NUMBER_RE.findall(text):
        try:
            numbers.append(float(match.replace(",", "")))
        except ValueError:
            continue
    return numbers


def _numbers_match_metric(text: str, allowed_numbers: Sequence[float]) -> bool:
    extracted = _extract_numbers(text)
    if not extracted:
        return True
    if not allowed_numbers:
        return False
    for num in extracted:
        if not any(abs(num - allowed) <= 0.1 for allowed in allowed_numbers):
            return False
    return True


def build_what_this_means(
    metric_key: str,
    analysis: Mapping[str, Any],
    request: HiringRequest | None,
) -> str:
    """Return one deterministic CSM action line strictly supported by metric_key."""
    relevant_count = int(analysis.get("relevant_count") or 0)

    if metric_key == "demand.relevant_count":
        total = analysis.get("total_matches")
        if relevant_count < 10:
            return (
                "Confirm whether the client can widen role title or location criteria before "
                f"locking timelines (only {relevant_count} relevant posting(s) matched)."
            )
        if total is not None:
            return (
                f"Scope sourcing effort to {relevant_count} verified title matches rather than "
                f"{total} raw search hits when planning outreach with the client."
            )
        return f"Prioritise outreach and screening across these {relevant_count} verified role matches."

    if metric_key == "demand.total_matches":
        total = analysis.get("total_matches")
        return (
            f"Anchor client volume updates on {relevant_count} verified title matches rather than "
            f"{total} unscreened search hits."
        )

    if metric_key == "salary.median":
        sal = analysis.get("salary") or {}
        sample_size = int(sal.get("sample_size") or 0)
        if sample_size < 5:
            return (
                "Confirm the budget directly with the client before quoting a band "
                f"(only {sample_size}/{relevant_count} posting(s) disclosed verified annual pay)."
            )
        return (
            f"Use {sal['currency']} {sal['p25']:,.0f}-{sal['p75']:,.0f} "
            f"(median {sal['currency']} {sal['median']:,.0f}) to calibrate budget expectations "
            f"with the client ({sample_size} disclosed posting(s))."
        )

    if metric_key.startswith("skills.top_"):
        top_skills = analysis.get("top_skills") or []
        full_n = int(analysis.get("full_descriptions_analysed") or 0)
        rank = int(metric_key.rsplit("_", 1)[-1]) - 1
        if 0 <= rank < len(top_skills):
            target = top_skills[rank]
            if rank == 0:
                tied = [
                    s["skill"]
                    for s in top_skills
                    if s["posting_count"] == target["posting_count"]
                ]
                skill_names = ", ".join(tied) if len(tied) >= 2 else target["skill"]
            else:
                skill_names = target["skill"]
            return (
                f"Confirm with the client which of {skill_names} ({target['posting_count']}/{full_n} "
                "full descriptions) are hard screening cutoffs versus trainable before reviewing profiles."
            )

    if metric_key == "employers.top_1":
        top_employers = analysis.get("top_employers") or []
        if top_employers:
            emp = top_employers[0]
            distinct = int(analysis.get("distinct_employers") or 0)
            return (
                f"Review {emp['employer']}'s {emp['posting_count']} posting(s) with the client "
                f"as a local role benchmark across {distinct} hiring employer(s)."
            )

    if metric_key == "recency.older_than_stale_days":
        rec = analysis.get("recency") or {}
        dated = int(rec.get("dated_count") or 0)
        older = int(rec.get("older_than_stale_days") or 0)
        stale_days = int(rec.get("stale_days") or 21)
        if analysis.get("using_saved_data"):
            return (
                "Run a live search before citing posting age to the client, because saved probe "
                f"timestamps reflect capture time ({older}/{dated} older than {stale_days} days)."
            )
        if dated > 0 and older * 2 >= dated:
            return (
                "Ask the client if strict role criteria are slowing turnaround before launch "
                f"({older}/{dated} dated postings are older than {stale_days} days)."
            )
        return (
            f"Keep client shortlist feedback fast, as {dated - older}/{dated} dated postings "
            f"appeared within {stale_days} days."
        )

    role = request.role if request else "target role"
    return f"Review this {role} metric with the client before finalizing intake criteria."


def _template_insight_for_key(
    metric_key: str,
    analysis: Mapping[str, Any],
    request: HiringRequest | None,
) -> GroundedInsight | None:
    registry = analysis.get("metric_registry") or {}
    entry = registry.get(metric_key)
    if entry is None:
        return None

    role = request.role if request else "the target role"
    location = request.location if request else "the target location"

    if metric_key == "demand.relevant_count":
        total = analysis.get("total_matches")
        total_part = f" (primary Adzuna total_matches={total})" if total is not None else ""
        text = (
            f"Filtered {analysis['relevant_count']} relevant posting(s) for {role} "
            f"in {location}{total_part}."
        )
    elif metric_key == "demand.total_matches":
        text = f"Primary Adzuna search reported {entry['value']} total matches across {analysis['relevant_count']} analysed postings."
    elif metric_key == "salary.median":
        sal = analysis["salary"]
        req_cur = sal.get("requested_currency")
        cur = sal.get("currency")
        cur_note = (
            f" Reported in local {cur} (requested {req_cur}; no currency conversion)."
            if req_cur and cur and req_cur != cur
            else ""
        )
        if int(sal.get("sample_size") or 0) < 5:
            text = (
                f"Verified annual pay data in {cur} is too thin to headline a median "
                f"(disclosed in {sal['sample_size']}/{analysis['relevant_count']} postings, "
                f"{sal['disclosure_share_pct']}%; minimum 5 required).{cur_note}"
            )
        else:
            text = (
                f"Verified annual median pay is {cur} {sal['median']:,.0f} "
                f"(middle 50%: {cur} {sal['p25']:,.0f}-{sal['p75']:,.0f}, "
                f"disclosure {sal['disclosure_share_pct']}%).{cur_note}"
            )
    elif metric_key == "skills.top_1":
        top_skills = analysis["top_skills"]
        top_skill = top_skills[0]
        full_n = analysis["full_descriptions_analysed"]
        tied = [s for s in top_skills if s["posting_count"] == top_skill["posting_count"]]
        if len(tied) >= 2:
            names = ", ".join(s["skill"] for s in tied)
            text = (
                f"{names} each appear in {top_skill['share_pct']}% "
                f"({top_skill['posting_count']}/{full_n}) of full description(s)."
            )
        else:
            text = (
                f"Most frequent skill across {full_n} full description(s) is "
                f"{top_skill['skill']} ({top_skill['posting_count']}/{full_n}, {top_skill['share_pct']}%)."
            )
    elif metric_key == "employers.top_1":
        emp = analysis["top_employers"][0]
        text = (
            f"Top hiring employer in sample is {emp['employer']} ({emp['posting_count']} posting(s)) "
            f"across {analysis['distinct_employers']} distinct employer(s)."
        )
    elif metric_key == "recency.older_than_stale_days":
        rec = analysis["recency"]
        pct = round(rec["older_than_stale_share"] * 100.0, 1)
        text = (
            f"{rec['older_than_stale_days']}/{rec['dated_count']} dated posting(s) "
            f"({pct}%) are older than {rec['stale_days']} days."
        )
    else:
        text = f"{metric_key}: {entry['value']}."

    return GroundedInsight(
        text=text,
        what_this_means=build_what_this_means(metric_key, analysis, request),
        metric_key=metric_key,
        n=int(entry["n"]),
        confidence=entry["confidence"],
        posting_ids=list(entry.get("posting_ids") or []),
    )


def build_template_insights(
    analysis: Mapping[str, Any],
    request: HiringRequest | None,
) -> list[GroundedInsight]:
    """Generate up to 5 deterministic code-templated insights across categories."""
    insights: list[GroundedInsight] = []
    for key in _INSIGHT_ORDER:
        item = _template_insight_for_key(key, analysis, request)
        if item is not None:
            insights.append(item)
        if len(insights) >= 5:
            break
    return insights


def validate_insights(
    insights: Sequence[NarrativeInsight],
    analysis: Mapping[str, Any],
    request: HiringRequest | None,
) -> tuple[list[GroundedInsight], list[str]]:
    """Validate keys and numbers in LLM insight text; replace mismatches with templates."""
    metric_registry = analysis.get("metric_registry") or {}
    accepted: list[GroundedInsight] = []
    rejected_keys: list[str] = []
    seen_keys: set[str] = set()

    for insight in insights:
        if len(accepted) >= 5:
            break
        key = insight.metric_key
        if key in seen_keys:
            continue
        entry = metric_registry.get(key)
        if entry is None:
            rejected_keys.append(key)
            continue

        allowed_numbers = entry.get("allowed_numbers") or []
        sal_sample = int((analysis.get("salary") or {}).get("sample_size") or 0)
        if not _numbers_match_metric(insight.text, allowed_numbers):
            rejected_keys.append(f"{key} (number mismatch)")
            fallback_item = _template_insight_for_key(key, analysis, request)
            if fallback_item is not None:
                accepted.append(fallback_item)
                seen_keys.add(key)
            continue

        if _STALE_PHRASE_RE.search(insight.text):
            rejected_keys.append(f"{key} (vague stale wording)")
            fallback_item = _template_insight_for_key(key, analysis, request)
            if fallback_item is not None:
                accepted.append(fallback_item)
                seen_keys.add(key)
            continue

        if (
            key == "salary.median"
            and sal_sample < 5
            and "too thin" not in insight.text.lower()
        ):
            rejected_keys.append(f"{key} (thin pay guard)")
            fallback_item = _template_insight_for_key(key, analysis, request)
            if fallback_item is not None:
                accepted.append(fallback_item)
                seen_keys.add(key)
            continue

        accepted.append(
            GroundedInsight(
                text=insight.text,
                what_this_means=build_what_this_means(key, analysis, request),
                metric_key=key,
                n=int(entry["n"]),
                confidence=entry["confidence"],
                posting_ids=list(entry.get("posting_ids") or []),
            )
        )
        seen_keys.add(key)

    if not accepted and metric_registry:
        accepted = build_template_insights(analysis, request)

    return accepted[:5], rejected_keys


def build_executive_summary(
    analysis: Mapping[str, Any],
    request: HiringRequest | None,
) -> str:
    """Build a 2-3 sentence summary from role, location, total matches, skills, pay, outlook."""
    role = request.role if request else "Target role"
    location = request.location if request else "target location"
    relevant_count = int(analysis.get("relevant_count") or 0)
    total_matches = analysis.get("total_matches")
    outlook_label = str(analysis.get("outlook_label") or "Competitive")

    if relevant_count == 0:
        total_part = f" (primary Adzuna total_matches={total_matches})" if total_matches is not None else ""
        return (
            f"No relevant postings were found for {role} in {location}{total_part}. "
            f"Outlook is {outlook_label} with no market numbers invented."
        )

    total_phrase = (
        f" against {total_matches} primary Adzuna matches"
        if total_matches is not None
        else ""
    )
    sentence_1 = (
        f"Scout analysed {relevant_count} relevant {role} posting(s) in {location}"
        f"{total_phrase}."
    )

    top_skills = analysis.get("top_skills") or []
    skills_phrase = (
        f"top skills include {', '.join(s['skill'] for s in top_skills[:3])}"
        if top_skills
        else "no repeated skills met the minimum 2-mention threshold"
    )
    sal = analysis.get("salary") or {}
    sal_n = int(sal.get("sample_size") or 0)
    req_cur = sal.get("requested_currency")
    actual_cur = sal.get("currency")
    cur_diff = bool(req_cur and actual_cur and req_cur != actual_cur)
    cur_suffix = f" in local {actual_cur} (requested {req_cur}, no conversion)" if cur_diff else ""
    if sal_n >= 5 and sal.get("median") is not None:
        pay_phrase = (
            f"verified annual median pay{cur_suffix} is {actual_cur} {sal['median']:,.0f} "
            f"(n={sal_n})"
        )
    elif sal_n > 0:
        pay_phrase = (
            f"verified pay data{cur_suffix} is too thin to headline a median "
            f"(n={sal_n}; minimum 5 required)"
        )
    else:
        pay_phrase = "no verified annual salary data was disclosed"
    sentence_2 = f"Across full descriptions, {skills_phrase}, while {pay_phrase}."

    work_mode = (request.work_mode or "").strip().lower() if request else ""
    remote_clause = (
        " Note: JSearch filtered for remote roles, while Adzuna has no remote filter so Adzuna totals and salaries may include on-site roles."
        if work_mode == "remote"
        else ""
    )
    sentence_3 = (
        f"Market outlook is rated {outlook_label} "
        f"(Confidence: {analysis.get('outlook_confidence', 'Low')}).{remote_clause}"
    )
    return f"{sentence_1} {sentence_2} {sentence_3}"


def build_template_narrative(
    analysis: Mapping[str, Any],
    request: HiringRequest | None,
) -> NarrativeDraft:
    """Deterministic template narrative used when both Gemini and Groq fail."""
    templated = build_template_insights(analysis, request)
    return NarrativeDraft(
        outlook_reason=str(analysis.get("outlook_reason") or ""),
        executive_summary=build_executive_summary(analysis, request),
        insights=[
            NarrativeInsight(text=item.text, metric_key=item.metric_key)
            for item in templated
        ],
    )


def render_market_brief_markdown(brief: MarketBrief) -> str:
    """Render a MarketBrief into clean, auditable Markdown (without raw posting IDs)."""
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
        "## Recommendations",
        f"- **Recommended Title:** {brief.recommendations.recommended_title} ({brief.recommendations.title_rule})",
        (
            f"- **Salary Band:** {brief.recommendations.salary_band} "
            f"(Confidence: {brief.recommendations.salary_confidence})"
            if brief.recommendations.salary_band
            else f"- **Salary Band:** None — {brief.recommendations.salary_band_note} "
            f"(Confidence: {brief.recommendations.salary_confidence})"
        ),
        (
            f"- **Top 5 Skills:** {', '.join(brief.recommendations.top_skills)}"
            if brief.recommendations.top_skills
            else "- **Top 5 Skills:** None with >=2 mentions"
        ),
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
        *(
            [
                "- **Work mode:** remote (filtered via JSearch `work_from_home=true`; "
                "Adzuna has no remote filter, so Adzuna total_matches and salaries may include on-site roles)"
            ]
            if (brief.request and (brief.request.work_mode or "").strip().lower() == "remote")
            else (
                [
                    f"- **Work mode:** {brief.request.work_mode} "
                    f"(no filtering applied; neither Adzuna nor JSearch supports {brief.request.work_mode} filtering)"
                ]
                if (
                    brief.request
                    and (brief.request.work_mode or "").strip().lower() in ("hybrid", "on-site")
                )
                else []
            )
        ),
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
            f"## Top Skills (top 10 with >=2 mentions; Full Descriptions Analysed: n={brief.run_notes.full_descriptions_analysed}, Confidence: {brief.skills_confidence})",
        ]
    )
    if brief.top_skills:
        for skill in brief.top_skills:
            lines.append(
                f"- {skill.skill}: {skill.posting_count}/{brief.run_notes.full_descriptions_analysed} ({skill.share_pct}%)"
            )
    else:
        lines.append("- No skills appeared in at least 2 full descriptions.")

    lines.extend(
        [
            "",
            f"## Annual Compensation (Verified n={brief.salary.sample_size}, Confidence: {brief.salary_confidence})",
            f"- **Disclosure share:** {brief.salary.disclosure_share_pct}% ({brief.salary.sample_size}/{brief.relevant_count})",
            f"- **Methodology:** {brief.salary.methodology}",
        ]
    )
    if brief.salary.sample_size > 0 and brief.salary.median is not None:
        lines.extend(
            [
                f"- **Currency / Period:** {brief.salary.currency} ({brief.salary.period})",
                *(
                    [
                        f"- **Currency note:** Requested {brief.salary.requested_currency}, which differed from disclosed postings; "
                        f"reported in local {brief.salary.currency} with no currency conversion."
                    ]
                    if (
                        brief.salary.requested_currency
                        and brief.salary.currency
                        and brief.salary.requested_currency != brief.salary.currency
                    )
                    else []
                ),
                *(
                    [
                        "- **Remote caveat:** Adzuna has no remote filter, so Adzuna-sourced salaries may include on-site roles."
                    ]
                    if (
                        brief.request
                        and (brief.request.work_mode or "").strip().lower() == "remote"
                    )
                    else []
                ),
                f"- **Median:** {brief.salary.currency} {brief.salary.median:,.2f}",
                f"- **Middle 50% (P25-P75):** {brief.salary.currency} {brief.salary.p25:,.2f} - {brief.salary.p75:,.2f}",
            ]
        )
    else:
        lines.append("- No verified, positive, single-currency annual salaries available.")

    lines.extend(["", "## Grounded Insights"])
    if brief.insights:
        for insight in brief.insights:
            lines.append(
                f"- {insight.text} (based on {insight.n} postings, confidence: {insight.confidence}, metric: `{insight.metric_key}`)"
            )
            if insight.what_this_means:
                lines.append(f"  - **What this means:** {insight.what_this_means}")
    else:
        lines.append("- No validated metric-cited insights generated.")

    lines.extend(
        [
            "",
            "## Run Notes",
            f"- **Postings collected / deduped / analysed:** {brief.run_notes.postings_collected} / {brief.run_notes.postings_deduped} / {brief.run_notes.postings_analysed}",
            f"- **Full descriptions analysed / snippets excluded:** {brief.run_notes.full_descriptions_analysed} / {brief.run_notes.snippet_only_excluded}",
            f"- **Truncated descriptions / failed skill batches / missing skill postings:** {brief.run_notes.truncated_descriptions} / {brief.run_notes.failed_skill_batches} / {brief.run_notes.missing_skill_postings}",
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
    outlook_reason: str,
    executive_summary: str,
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
        outlook_reason=outlook_reason,
        executive_summary=executive_summary,
        top_skills=[SkillStat(**item) for item in analysis.get("top_skills") or []],
        per_posting_skills=[
            PostingSkills(**item)
            for item in analysis.get("per_posting_skills") or []
        ],
        top_employers=[
            EmployerStat(**item) for item in analysis.get("top_employers") or []
        ],
        recency=RecencyStats(**analysis["recency"]),
        salary=SalaryStats(**analysis["salary"]),
        recommendations=Recommendations(**analysis["recommendations"]),
        insights=insights,
        rejected_insight_keys=rejected_keys,
        run_notes=run_notes,
        generated_at=generated_at,
    )
