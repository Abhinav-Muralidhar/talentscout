"""Pure Python market analytics, confidence scoring, and outlook heuristic."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
import statistics
from typing import Any, Literal

from scout.config import ScoutConfig
from scout.domain.skills import aggregate_skills
from scout.schemas import (
    EmployerStat,
    JobPosting,
    RecencyStats,
    SalaryStats,
    SkillBatchResult,
)

ANNUAL_PERIODS: frozenset[str] = frozenset({"annual", "year", "yearly"})
OUTLOOK_PROXY_DISCLAIMER = "Demand-only proxy with no talent supply data."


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
        return (
            SalaryStats(
                sample_size=0,
                disclosure_share_pct=0.0,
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

    stats = SalaryStats(
        sample_size=sample_size,
        disclosure_share_pct=disclosure_share,
        currency=selected_currency,
        period="annual",
        median=round(float(statistics.median(sorted_vals)), 2),
        p25=round(_linear_percentile(sorted_vals, 0.25), 2),
        p75=round(_linear_percentile(sorted_vals, 0.75), 2),
        excluded_predicted=excluded_predicted,
        excluded_non_positive=excluded_non_positive,
        excluded_missing_currency=excluded_missing_currency,
        excluded_other_currency=excluded_other_currency,
        excluded_non_annual=excluded_non_annual,
    )
    return stats, selected_ids


def determine_outlook(
    *,
    relevant_count: int,
    total_matches: int | None,
    distinct_employers: int,
    recency: RecencyStats,
    config: ScoutConfig,
    allow_hard_to_fill: bool = True,
) -> tuple[Literal["Favourable", "Competitive", "Hard to fill"], Literal["High", "Medium", "Low"], bool, str]:
    """Determine outlook rating using documented thresholds checked in strict order."""
    if relevant_count < config.outlook_min_evidenced_postings:
        return (
            "Competitive",
            "Low",
            True,
            "Competitive (default, not evidenced)",
        )

    if (
        allow_hard_to_fill
        and recency.dated_count > 0
        and recency.older_than_stale_share >= config.outlook_stale_share_threshold
    ):
        return (
            "Hard to fill",
            confidence_for_n(relevant_count),
            False,
            "Hard to fill",
        )

    is_competitive = (
        total_matches is not None and total_matches >= config.outlook_competitive_total_matches
    ) or distinct_employers >= config.outlook_competitive_employers
    if is_competitive:
        return (
            "Competitive",
            confidence_for_n(relevant_count),
            False,
            "Competitive",
        )

    return (
        "Favourable",
        confidence_for_n(relevant_count),
        False,
        "Favourable",
    )


def compute_market_analysis(
    *,
    relevant_postings: Sequence[JobPosting],
    skill_batches: Sequence[SkillBatchResult],
    total_matches: int | None,
    preferred_currency: str | None,
    config: ScoutConfig,
    date_window_broadened: bool = False,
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

    full_descriptions_analysed = sum(
        batch.full_descriptions_analysed for batch in skill_batches
    )
    top_skills, skill_posting_ids = aggregate_skills(
        skill_batches,
        full_descriptions_analysed=full_descriptions_analysed,
    )

    demand_confidence = confidence_for_n(relevant_count)
    skills_confidence = confidence_for_n(full_descriptions_analysed)
    salary_confidence = confidence_for_n(salary.sample_size)

    outlook_rating, outlook_confidence, outlook_is_default, outlook_label = determine_outlook(
        relevant_count=relevant_count,
        total_matches=total_matches,
        distinct_employers=distinct_employers,
        recency=recency,
        config=config,
        allow_hard_to_fill=not date_window_broadened,
    )

    metric_registry: dict[str, dict[str, Any]] = {
        "demand.relevant_count": {
            "value": relevant_count,
            "n": relevant_count,
            "confidence": demand_confidence,
            "posting_ids": all_ids,
        },
        "demand.sources": {
            "value": sources_breakdown,
            "n": relevant_count,
            "confidence": demand_confidence,
            "posting_ids": all_ids,
        },
        "recency.last_7d": {
            "value": recency.last_7d,
            "n": recency.dated_count,
            "confidence": confidence_for_n(recency.dated_count),
            "posting_ids": recency_ids["last_7d"],
        },
        "recency.older_than_stale_days": {
            "value": recency.older_than_stale_days,
            "n": recency.dated_count,
            "confidence": confidence_for_n(recency.dated_count),
            "posting_ids": recency_ids["older_than_stale_days"],
        },
        "employers.distinct_count": {
            "value": distinct_employers,
            "n": relevant_count,
            "confidence": demand_confidence,
            "posting_ids": all_ids,
        },
        "skills.full_descriptions_analysed": {
            "value": full_descriptions_analysed,
            "n": full_descriptions_analysed,
            "confidence": skills_confidence,
            "posting_ids": sorted({pid for pids in skill_posting_ids.values() for pid in pids}),
        },
        "salary.sample_size": {
            "value": salary.sample_size,
            "n": salary.sample_size,
            "confidence": salary_confidence,
            "posting_ids": salary_ids,
        },
        "salary.disclosure_share_pct": {
            "value": salary.disclosure_share_pct,
            "n": salary.sample_size,
            "confidence": salary_confidence,
            "posting_ids": salary_ids,
        },
        "outlook.rating": {
            "value": outlook_label,
            "n": relevant_count,
            "confidence": outlook_confidence,
            "posting_ids": all_ids,
        },
    }

    if total_matches is not None:
        metric_registry["demand.total_matches"] = {
            "value": total_matches,
            "n": relevant_count,
            "confidence": demand_confidence,
            "posting_ids": all_ids,
        }

    if top_employers:
        top_emp = top_employers[0]
        metric_registry["employers.top_1"] = {
            "value": f"{top_emp.employer} ({top_emp.posting_count})",
            "n": relevant_count,
            "confidence": demand_confidence,
            "posting_ids": employer_ids.get(top_emp.employer, []),
        }

    for idx, skill_stat in enumerate(top_skills[:3], start=1):
        metric_registry[f"skills.top_{idx}"] = {
            "value": f"{skill_stat.skill} ({skill_stat.posting_count}/{full_descriptions_analysed}, {skill_stat.share_pct}%)",
            "n": full_descriptions_analysed,
            "confidence": skills_confidence,
            "posting_ids": skill_posting_ids.get(skill_stat.skill, []),
        }

    if salary.sample_size > 0 and salary.median is not None:
        metric_registry["salary.median"] = {
            "value": f"{salary.currency} {salary.median:,.0f}",
            "n": salary.sample_size,
            "confidence": salary_confidence,
            "posting_ids": salary_ids,
        }
        metric_registry["salary.middle_50"] = {
            "value": f"{salary.currency} {salary.p25:,.0f} - {salary.p75:,.0f}",
            "n": salary.sample_size,
            "confidence": salary_confidence,
            "posting_ids": salary_ids,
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
        "outlook_proxy_disclaimer": OUTLOOK_PROXY_DISCLAIMER,
        "date_window_broadened": date_window_broadened,
        "recency": recency.model_dump(),
        "top_employers": [emp.model_dump() for emp in top_employers],
        "distinct_employers": distinct_employers,
        "top_skills": [s.model_dump() for s in top_skills],
        "salary": salary.model_dump(),
        "metric_registry": metric_registry,
    }
