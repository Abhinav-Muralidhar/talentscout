"""Pure Python market analytics, confidence scoring, outlook, and recommendations."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
import statistics
from typing import Any, Literal

from scout.config import ScoutConfig
from scout.domain.skills import aggregate_skills, build_excluded_role_terms
from scout.schemas import (
    EmployerStat,
    JobPosting,
    RecencyStats,
    Recommendations,
    SalaryStats,
    SkillBatchResult,
)

ANNUAL_PERIODS: frozenset[str] = frozenset({"annual", "year", "yearly"})
OUTLOOK_PROXY_DISCLAIMER = "Demand-only proxy with no talent supply data."
RECOMMENDED_TITLE_RULE = (
    "Most common normalized title among relevant postings "
    "(tie-broken by target role, then alphabetically)."
)
SALARY_MEDIAN_METHODOLOGY = (
    "Calculated from verified, positive, non-predicted annual postings in one currency "
    "using each posting's midpoint ((salary_min + salary_max) / 2, or the single "
    "provided bound when only min or max is present)."
)


def confidence_for_n(n: int) -> Literal["High", "Medium", "Low"]:
    """Map evidence sample size n to confidence tier."""
    if n >= 30:
        return "High"
    if n >= 10:
        return "Medium"
    return "Low"


def _parse_iso_datetime(value: str) -> datetime | None:
    cleaned = value.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = f"{cleaned[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def compute_recommended_title(
    postings: Sequence[JobPosting],
    fallback_role: str | None,
) -> str:
    """Select the most common normalized title among relevant postings."""
    if not postings:
        return fallback_role or "Unknown Role"

    counts: Counter[str] = Counter()
    display_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for posting in postings:
        cleaned = " ".join(posting.title.split())
        norm = cleaned.lower()
        counts[norm] += 1
        display_counts[norm][cleaned] += 1

    fallback_norm = " ".join((fallback_role or "").split()).lower()
    best_norm = sorted(
        counts.items(),
        key=lambda item: (-item[1], item[0] != fallback_norm, item[0]),
    )[0][0]
    best_display = sorted(
        display_counts[best_norm].items(),
        key=lambda item: (-item[1], item[0]),
    )[0][0]
    return best_display


def compute_recommendations(
    *,
    relevant_postings: Sequence[JobPosting],
    fallback_role: str | None,
    salary: SalaryStats,
    salary_confidence: Literal["High", "Medium", "Low"],
    top_skills: Sequence[Any],
) -> Recommendations:
    """Build code-computed Recommendations with >=5 salary guard and top 5 skills."""
    recommended_title = compute_recommended_title(relevant_postings, fallback_role)

    if salary.sample_size >= 5 and salary.p25 is not None and salary.p75 is not None and salary.median is not None:
        salary_band = (
            f"{salary.currency} {salary.p25:,.0f} - {salary.p75:,.0f} "
            f"(median {salary.currency} {salary.median:,.0f}, annual)"
        )
        salary_band_note = (
            f"Based on {salary.sample_size} verified annual salary posting(s) (P25-P75)."
        )
    else:
        salary_band = None
        salary_band_note = (
            f"No salary band recommended: only {salary.sample_size} verified annual "
            "salary posting(s) (< 5 minimum)."
        )

    return Recommendations(
        recommended_title=recommended_title,
        title_rule=RECOMMENDED_TITLE_RULE,
        salary_band=salary_band,
        salary_band_note=salary_band_note,
        salary_confidence=salary_confidence,
        top_skills=[s.skill for s in top_skills[:5]],
    )


def compute_recency(
    postings: Sequence[JobPosting],
    *,
    now: datetime | None = None,
    stale_days: int = 21,
) -> tuple[RecencyStats, dict[str, list[str]]]:
    """Bucket posting ages into <=24h, <=7d, <=stale_days, and >stale_days."""
    ref_now = now or datetime.now(timezone.utc)
    buckets: dict[str, list[str]] = {
        "last_24h": [],
        "last_7d": [],
        "within_stale_days": [],
        "older_than_stale_days": [],
        "unknown": [],
    }
    dated_ids: list[str] = []

    for posting in postings:
        pid = f"{posting.source}:{posting.id}"
        dt = _parse_iso_datetime(posting.created_at)
        if dt is None:
            buckets["unknown"].append(pid)
            continue

        dated_ids.append(pid)
        age_days = max(0.0, (ref_now - dt).total_seconds() / 86_400.0)
        if age_days <= 1.0:
            buckets["last_24h"].append(pid)
        if age_days <= 7.0:
            buckets["last_7d"].append(pid)
        if age_days <= float(stale_days):
            buckets["within_stale_days"].append(pid)
        else:
            buckets["older_than_stale_days"].append(pid)

    dated_count = len(dated_ids)
    older_count = len(buckets["older_than_stale_days"])
    older_share = round(older_count / dated_count, 4) if dated_count > 0 else 0.0
    buckets["dated"] = dated_ids

    stats = RecencyStats(
        stale_days=stale_days,
        dated_count=dated_count,
        last_24h=len(buckets["last_24h"]),
        last_7d=len(buckets["last_7d"]),
        within_stale_days=len(buckets["within_stale_days"]),
        older_than_stale_days=older_count,
        unknown_date=len(buckets["unknown"]),
        older_than_stale_share=older_share,
    )
    return stats, buckets


def compute_top_employers(
    postings: Sequence[JobPosting],
    limit: int = 10,
) -> tuple[list[EmployerStat], int, dict[str, list[str]]]:
    """Count distinct named employers and return top employers sorted descending."""
    counts: Counter[str] = Counter()
    display_names: dict[str, str] = {}
    posting_ids: dict[str, list[str]] = defaultdict(list)

    for posting in postings:
        company = (posting.company or "").strip()
        if not company or company.lower() == "unknown":
            continue
        key = " ".join(company.lower().split())
        counts[key] += 1
        display_names.setdefault(key, company)
        posting_ids[key].append(f"{posting.source}:{posting.id}")

    ranked = sorted(counts.items(), key=lambda item: (-item[1], display_names[item[0]]))
    top = [
        EmployerStat(employer=display_names[key], posting_count=count)
        for key, count in ranked[:limit]
    ]
    top_ids = {display_names[key]: posting_ids[key] for key, _ in ranked[:limit]}
    return top, len(counts), top_ids


def _linear_percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty sequence.")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * p
    low = int(pos)
    high = min(low + 1, len(sorted_vals) - 1)
    frac = pos - low
    return sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * frac


def compute_salary_stats(
    postings: Sequence[JobPosting],
    preferred_currency: str | None = None,
) -> tuple[SalaryStats, list[str]]:
    """Compute annual single-currency median and middle 50% from verified salaries."""
    excluded_predicted = 0
    excluded_non_positive = 0
    excluded_missing_currency = 0
    excluded_non_annual = 0

    candidates: list[tuple[str, float, str]] = []
    for posting in postings:
        if posting.salary_is_predicted:
            excluded_predicted += 1
            continue

        s_min = posting.salary_min if (posting.salary_min is not None and posting.salary_min > 0) else None
        s_max = posting.salary_max if (posting.salary_max is not None and posting.salary_max > 0) else None
        if s_min is None and s_max is None:
            if posting.salary_min is not None or posting.salary_max is not None:
                excluded_non_positive += 1
            continue

        if not posting.currency:
            excluded_missing_currency += 1
            continue

        period = (posting.salary_period or "").strip().lower()
        if period not in ANNUAL_PERIODS:
            excluded_non_annual += 1
            continue

        midpoint = (s_min + s_max) / 2.0 if (s_min is not None and s_max is not None) else float(s_min or s_max)
        candidates.append((posting.currency.upper(), midpoint, f"{posting.source}:{posting.id}"))

    if not candidates:
        req_cur = (
            preferred_currency.strip().upper()
            if preferred_currency and preferred_currency.strip()
            else None
        )
        return (
            SalaryStats(
                sample_size=0,
                disclosure_share_pct=0.0,
                requested_currency=req_cur,
                methodology=SALARY_MEDIAN_METHODOLOGY,
                excluded_predicted=excluded_predicted,
                excluded_non_positive=excluded_non_positive,
                excluded_missing_currency=excluded_missing_currency,
                excluded_non_annual=excluded_non_annual,
            ),
            [],
        )

    currency_counts = Counter(cur for cur, _, _ in candidates)
    if preferred_currency and preferred_currency.upper() in currency_counts:
        selected_currency = preferred_currency.upper()
    else:
        selected_currency = sorted(
            currency_counts.items(),
            key=lambda item: (-item[1], item[0]),
        )[0][0]

    selected_values: list[float] = []
    selected_ids: list[str] = []
    excluded_other_currency = 0
    for cur, val, pid in candidates:
        if cur == selected_currency:
            selected_values.append(val)
            selected_ids.append(pid)
        else:
            excluded_other_currency += 1

    sorted_vals = sorted(selected_values)
    sample_size = len(sorted_vals)
    disclosure_share = round((sample_size / len(postings)) * 100.0, 1) if postings else 0.0

    req_cur = (
        preferred_currency.strip().upper()
        if preferred_currency and preferred_currency.strip()
        else None
    )
    stats = SalaryStats(
        sample_size=sample_size,
        disclosure_share_pct=disclosure_share,
        currency=selected_currency,
        requested_currency=req_cur,
        period="annual",
        median=round(float(statistics.median(sorted_vals)), 2),
        p25=round(_linear_percentile(sorted_vals, 0.25), 2),
        p75=round(_linear_percentile(sorted_vals, 0.75), 2),
        methodology=SALARY_MEDIAN_METHODOLOGY,
        excluded_predicted=excluded_predicted,
        excluded_non_positive=excluded_non_positive,
        excluded_missing_currency=excluded_missing_currency,
        excluded_other_currency=excluded_other_currency,
        excluded_non_annual=excluded_non_annual,
    )
    return stats, selected_ids


def _outlook_confidence(relevant_count: int) -> Literal["Medium", "Low"]:
    """Cap outlook confidence at Medium because the heuristic is untested."""
    raw = confidence_for_n(relevant_count)
    return "Medium" if raw == "High" else raw


def determine_outlook(
    *,
    relevant_count: int,
    total_matches: int | None,
    distinct_employers: int,
    recency: RecencyStats,
    config: ScoutConfig,
    allow_hard_to_fill: bool = True,
    age_rule_skip_reason: str | None = None,
) -> tuple[
    Literal["Favourable", "Competitive", "Hard to fill"],
    Literal["High", "Medium", "Low"],
    bool,
    str,
    str,
]:
    """Determine outlook rating and code-written reason stating exact rule & numbers."""
    skip_prefix = f"{age_rule_skip_reason} " if age_rule_skip_reason else ""

    if relevant_count < config.outlook_min_evidenced_postings:
        reason = (
            f"{skip_prefix}Defaulted to Competitive (not evidenced) because relevant_count="
            f"{relevant_count} (< {config.outlook_min_evidenced_postings} minimum)."
        )
        return (
            "Competitive",
            "Low",
            True,
            "Competitive (default, not evidenced)",
            reason,
        )

    stale_pct = round(recency.older_than_stale_share * 100.0, 1)
    thresh_pct = round(config.outlook_stale_share_threshold * 100.0, 1)

    if (
        allow_hard_to_fill
        and recency.dated_count > 0
        and recency.older_than_stale_share >= config.outlook_stale_share_threshold
    ):
        reason = (
            f"Hard to fill rule fired: {recency.older_than_stale_days}/{recency.dated_count} "
            f"dated postings ({stale_pct}%) are older than {recency.stale_days} days "
            f"(>= {thresh_pct}% threshold)."
        )
        return (
            "Hard to fill",
            _outlook_confidence(relevant_count),
            False,
            "Hard to fill",
            reason,
        )

    matches_triggered = (
        total_matches is not None and total_matches >= config.outlook_competitive_total_matches
    )
    employers_triggered = distinct_employers >= config.outlook_competitive_employers

    if matches_triggered or employers_triggered:
        triggers = []
        if matches_triggered:
            triggers.append(
                f"total_matches={total_matches} (>= {config.outlook_competitive_total_matches})"
            )
        if employers_triggered:
            triggers.append(
                f"distinct_employers={distinct_employers} (>= {config.outlook_competitive_employers})"
            )
        reason = f"{skip_prefix}Competitive rule fired: {' and '.join(triggers)}."
        return (
            "Competitive",
            _outlook_confidence(relevant_count),
            False,
            "Competitive",
            reason,
        )

    reason = (
        f"{skip_prefix}Favourable rule fired: relevant_count={relevant_count}, "
        f"total_matches={total_matches}, distinct_employers={distinct_employers} "
        f"(< {config.outlook_competitive_employers})"
    )
    if allow_hard_to_fill and recency.dated_count > 0:
        reason += f", and {stale_pct}% older than {recency.stale_days} days (< {thresh_pct}%)."
    else:
        reason += "."

    return (
        "Favourable",
        _outlook_confidence(relevant_count),
        False,
        "Favourable",
        reason,
    )


def compute_market_analysis(
    *,
    relevant_postings: Sequence[JobPosting],
    skill_batches: Sequence[SkillBatchResult],
    total_matches: int | None,
    preferred_currency: str | None,
    fallback_role: str | None = None,
    excluded_role_phrases: Sequence[str] = (),
    config: ScoutConfig,
    date_window_broadened: bool = False,
    using_saved_data: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute all numeric metrics, confidence tiers, outlook, and metric registry."""
    relevant_count = len(relevant_postings)
    all_ids = [f"{p.source}:{p.id}" for p in relevant_postings]
    sources_breakdown = dict(Counter(p.source for p in relevant_postings))

    recency, recency_ids = compute_recency(
        relevant_postings,
        now=now,
        stale_days=config.outlook_stale_days,
    )
    top_employers, distinct_employers, employer_ids = compute_top_employers(
        relevant_postings
    )
    salary, salary_ids = compute_salary_stats(
        relevant_postings,
        preferred_currency=preferred_currency,
    )

    excluded_terms = build_excluded_role_terms(
        role=fallback_role,
        title_variants=excluded_role_phrases,
    )
    full_descriptions_analysed = sum(
        batch.full_descriptions_analysed for batch in skill_batches
    )
    all_skills, skill_posting_ids = aggregate_skills(
        skill_batches,
        full_descriptions_analysed=full_descriptions_analysed,
        excluded_terms=excluded_terms,
    )
    top_skills = [s for s in all_skills if s.posting_count >= 2][:10]

    per_posting_skills: list[dict[str, Any]] = []
    seen_skill_pids: set[tuple[str, str]] = set()
    for batch in sorted(skill_batches, key=lambda b: b.batch_index):
        for item in batch.posting_skills:
            pid = (item.source, item.id)
            if pid in seen_skill_pids:
                continue
            seen_skill_pids.add(pid)
            per_posting_skills.append(item.model_dump())

    demand_confidence = confidence_for_n(relevant_count)
    skills_confidence = confidence_for_n(full_descriptions_analysed)
    salary_confidence = confidence_for_n(salary.sample_size)

    allow_hard_to_fill = not date_window_broadened and not using_saved_data
    skip_reasons: list[str] = []
    if using_saved_data:
        skip_reasons.append(
            "Age rule skipped for saved job data (timestamps reflect saved capture)."
        )
    elif date_window_broadened:
        skip_reasons.append(
            f"Age rule skipped because search window was broadened past {config.initial_max_days_old} days."
        )
    age_rule_skip_reason = " ".join(skip_reasons) if skip_reasons else None

    (
        outlook_rating,
        outlook_confidence,
        outlook_is_default,
        outlook_label,
        outlook_reason,
    ) = determine_outlook(
        relevant_count=relevant_count,
        total_matches=total_matches,
        distinct_employers=distinct_employers,
        recency=recency,
        config=config,
        allow_hard_to_fill=allow_hard_to_fill,
        age_rule_skip_reason=age_rule_skip_reason,
    )

    recommendations = compute_recommendations(
        relevant_postings=relevant_postings,
        fallback_role=fallback_role,
        salary=salary,
        salary_confidence=salary_confidence,
        top_skills=top_skills,
    )

    metric_registry: dict[str, dict[str, Any]] = {}
    if relevant_count > 0:
        demand_nums = [float(relevant_count)]
        if total_matches is not None:
            demand_nums.append(float(total_matches))
        metric_registry["demand.relevant_count"] = {
            "value": relevant_count,
            "n": relevant_count,
            "confidence": demand_confidence,
            "posting_ids": all_ids,
            "allowed_numbers": demand_nums,
        }
    if total_matches is not None:
        metric_registry["demand.total_matches"] = {
            "value": total_matches,
            "n": relevant_count,
            "confidence": demand_confidence,
            "posting_ids": all_ids,
            "allowed_numbers": [float(total_matches), float(relevant_count)],
        }
    if recency.dated_count > 0:
        stale_pct = round(recency.older_than_stale_share * 100.0, 1)
        metric_registry["recency.older_than_stale_days"] = {
            "value": recency.older_than_stale_days,
            "n": recency.dated_count,
            "confidence": confidence_for_n(recency.dated_count),
            "posting_ids": recency_ids["older_than_stale_days"],
            "allowed_numbers": [
                float(recency.older_than_stale_days),
                float(recency.dated_count),
                float(recency.stale_days),
                float(recency.last_7d),
                stale_pct,
            ],
        }
    if top_employers:
        top_emp = top_employers[0]
        metric_registry["employers.top_1"] = {
            "value": f"{top_emp.employer} ({top_emp.posting_count})",
            "n": relevant_count,
            "confidence": demand_confidence,
            "posting_ids": employer_ids.get(top_emp.employer, []),
            "allowed_numbers": [
                float(top_emp.posting_count),
                float(distinct_employers),
                float(relevant_count),
            ],
        }
    if top_skills:
        for idx, skill_stat in enumerate(top_skills[:3], start=1):
            metric_registry[f"skills.top_{idx}"] = {
                "value": f"{skill_stat.skill} ({skill_stat.posting_count}/{full_descriptions_analysed}, {skill_stat.share_pct}%)",
                "n": full_descriptions_analysed,
                "confidence": skills_confidence,
                "posting_ids": skill_posting_ids.get(skill_stat.skill, []),
                "allowed_numbers": [
                    float(skill_stat.posting_count),
                    float(full_descriptions_analysed),
                    float(skill_stat.share_pct),
                ],
            }
    if salary.sample_size > 0 and salary.median is not None:
        if salary.sample_size < 5:
            metric_registry["salary.median"] = {
                "value": (
                    f"Thin pay data ({salary.sample_size}/{relevant_count}, "
                    f"{salary.disclosure_share_pct}% disclosure; < 5 minimum)"
                ),
                "n": salary.sample_size,
                "confidence": salary_confidence,
                "posting_ids": salary_ids,
                "allowed_numbers": [
                    float(salary.sample_size),
                    float(relevant_count),
                    float(salary.disclosure_share_pct),
                    5.0,
                ],
            }
        else:
            metric_registry["salary.median"] = {
                "value": f"{salary.currency} {salary.median:,.0f}",
                "n": salary.sample_size,
                "confidence": salary_confidence,
                "posting_ids": salary_ids,
                "allowed_numbers": [
                    float(salary.median),
                    float(salary.p25 or 0.0),
                    float(salary.p75 or 0.0),
                    float(salary.sample_size),
                    float(salary.disclosure_share_pct),
                    float(relevant_count),
                ],
            }

    return {
        "total_matches": total_matches,
        "relevant_count": relevant_count,
        "sources_breakdown": sources_breakdown,
        "demand_confidence": demand_confidence,
        "skills_confidence": skills_confidence,
        "salary_confidence": salary_confidence,
        "full_descriptions_analysed": full_descriptions_analysed,
        "outlook_rating": outlook_rating,
        "outlook_confidence": outlook_confidence,
        "outlook_is_default": outlook_is_default,
        "outlook_label": outlook_label,
        "outlook_reason": outlook_reason,
        "outlook_proxy_disclaimer": OUTLOOK_PROXY_DISCLAIMER,
        "date_window_broadened": date_window_broadened,
        "using_saved_data": using_saved_data,
        "recency": recency.model_dump(),
        "top_employers": [emp.model_dump() for emp in top_employers],
        "distinct_employers": distinct_employers,
        "top_skills": [s.model_dump() for s in top_skills],
        "per_posting_skills": per_posting_skills,
        "salary": salary.model_dump(),
        "recommendations": recommendations.model_dump(),
        "metric_registry": metric_registry,
    }
