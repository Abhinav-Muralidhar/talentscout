"""Skill normalization, grounding verification, and description eligibility."""

from collections import defaultdict
from collections.abc import Sequence
import re

from scout.config import ScoutConfig
from scout.schemas import JobPosting, SkillBatchResult, SkillStat

SKILL_ALIASES: dict[str, str] = {
    "py": "python",
    "python3": "python",
    "js": "javascript",
    "ts": "typescript",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "psql": "postgresql",
    "powerbi": "power bi",
    "ms power bi": "power bi",
    "microsoft power bi": "power bi",
    "ms excel": "excel",
    "microsoft excel": "excel",
    "reactjs": "react",
    "react.js": "react",
    "nodejs": "node.js",
    "node": "node.js",
    "ml": "machine learning",
    "ai": "artificial intelligence",
    "nlp": "natural language processing",
    "genai": "generative ai",
    "gcp": "google cloud",
    "google cloud platform": "google cloud",
    "amazon web services": "aws",
    "azure": "microsoft azure",
    "tf": "tensorflow",
    "sklearn": "scikit-learn",
    "scikit learn": "scikit-learn",
    "bq": "bigquery",
    "google bigquery": "bigquery",
    "google big query": "bigquery",
    "qliksense": "qlik sense",
    "sage maker": "sagemaker",
    "aws sagemaker": "sagemaker",
    "amazon sagemaker": "sagemaker",
    "llms": "llm",
    "gen ai": "generative ai",
    "data visualisation": "data visualization",
    "dataviz": "data visualization",
    "mssql": "sql server",
    "microsoft sql server": "sql server",
    "go": "golang",
}


def _build_canonical_terms() -> dict[str, tuple[str, ...]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for alias, canonical in SKILL_ALIASES.items():
        if canonical not in groups[canonical]:
            groups[canonical].append(canonical)
        if alias not in groups[canonical]:
            groups[canonical].append(alias)
    return {canonical: tuple(terms) for canonical, terms in groups.items()}


_CANONICAL_TERMS: dict[str, tuple[str, ...]] = _build_canonical_terms()


def is_full_description(posting: JobPosting, config: ScoutConfig) -> bool:
    """Return True only for full descriptions, excluding Adzuna 500-char snippets."""
    stripped = posting.description.strip()
    if len(stripped) < config.min_description_length:
        return False
    if posting.source == "adzuna" and len(stripped) <= config.adzuna_snippet_max_length:
        return False
    return True


def truncate_description(description: str, max_chars: int) -> tuple[str, bool]:
    """Truncate description to max_chars for LLM input, returning (text, truncated)."""
    if len(description) > max_chars:
        return description[:max_chars], True
    return description, False


def build_excluded_role_terms(
    role: str | None = None,
    title_variants: Sequence[str] = (),
) -> set[str]:
    """Build exact normalized whole-phrase exclusions for role title and variants."""
    excluded: set[str] = set()
    phrases: list[str] = []
    if role:
        phrases.append(role)
    phrases.extend(title_variants)

    for phrase in phrases:
        cleaned = " ".join(phrase.strip().lower().split())
        if not cleaned:
            continue
        for candidate in (cleaned, normalize_skill(cleaned)):
            excluded.add(candidate)
            if not candidate.endswith("s"):
                excluded.add(f"{candidate}s")
    return excluded


def normalize_skill(raw_skill: str) -> str:
    """Normalize whitespace, casing, and common skill aliases."""
    cleaned = " ".join(raw_skill.strip().lower().split())
    return SKILL_ALIASES.get(cleaned, cleaned)


def _term_in_text(term: str, text_lower: str) -> bool:
    if not term:
        return False
    pattern = rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"
    return re.search(pattern, text_lower) is not None


def filter_and_normalize_posting_skills(
    raw_skills: Sequence[str],
    posting_text: str,
    excluded_terms: set[str] | frozenset[str] = frozenset(),
) -> list[str]:
    """Keep only skills present in posting_text, normalize aliases, and count once."""
    text_lower = posting_text.lower()
    seen: set[str] = set()
    unique: list[str] = []

    for raw in raw_skills:
        raw_clean = " ".join(raw.strip().lower().split())
        if not raw_clean:
            continue
        normalized = normalize_skill(raw_clean)
        if raw_clean in excluded_terms or normalized in excluded_terms:
            continue
        candidate_terms = (raw_clean, normalized, *_CANONICAL_TERMS.get(normalized, ()))
        if not any(_term_in_text(term, text_lower) for term in candidate_terms):
            continue
        if normalized not in seen:
            seen.add(normalized)
            unique.append(normalized)

    return unique


def aggregate_skills(
    batches: Sequence[SkillBatchResult],
    full_descriptions_analysed: int,
    excluded_terms: set[str] | frozenset[str] = frozenset(),
) -> tuple[list[SkillStat], dict[str, list[str]]]:
    """Aggregate normalized skills across batches using full_descriptions_analysed as denominator."""
    counts: dict[str, int] = defaultdict(int)
    posting_ids_by_skill: dict[str, list[str]] = defaultdict(list)
    seen_postings_per_skill: dict[str, set[str]] = defaultdict(set)

    for batch in batches:
        for item in batch.posting_skills:
            posting_key = f"{item.source}:{item.id}"
            for skill in item.skills:
                normalized = normalize_skill(skill)
                if (
                    not normalized
                    or normalized in excluded_terms
                    or posting_key in seen_postings_per_skill[normalized]
                ):
                    continue
                seen_postings_per_skill[normalized].add(posting_key)
                counts[normalized] += 1
                posting_ids_by_skill[normalized].append(posting_key)

    denominator = full_descriptions_analysed
    stats = [
        SkillStat(
            skill=skill,
            posting_count=count,
            share_pct=round((count / denominator) * 100.0, 1) if denominator > 0 else 0.0,
        )
        for skill, count in counts.items()
    ]
    stats.sort(key=lambda s: (-s.posting_count, s.skill))
    return stats, dict(posting_ids_by_skill)
