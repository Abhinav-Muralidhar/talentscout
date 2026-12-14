"""Unit tests for skills grounding/aliases, Python analytics, outlook, and citations."""

from datetime import datetime, timedelta, timezone
import json
import re

from scout.config import ScoutConfig
from scout.domain.analytics import (
    compute_market_analysis,
    compute_salary_stats,
    confidence_for_n,
    determine_outlook,
)
from scout.domain.reporting import (
    build_executive_summary,
    build_market_brief_model,
    build_template_insights,
    dedupe_preserve_order,
    render_market_brief_markdown,
    validate_insights,
)
from scout.domain.skills import (
    build_excluded_role_terms,
    filter_and_normalize_posting_skills,
    is_full_description,
    truncate_description,
)
from scout.nodes.analyse import make_analyse_node
from scout.nodes.filter import is_seniority_compatible, matches_role_or_variant
from scout.nodes.skills import make_extract_skills_batch_node
from scout.schemas import (
    ExtractedPostingSkills,
    HiringRequest,
    JobPosting,
    NarrativeInsight,
    PostingSkills,
    RecencyStats,
    RunNotes,
    SkillBatchOutput,
    SkillBatchResult,
)
from scout.services.llm import FakeScoutLLM


def _posting(
    pid: str,
    *,
    source: str = "jsearch",
    company: str | None = "Acme",
    description: str = "We use Python, SQL, and PowerBI daily in analytics pipelines.",
    created_at: str = "2026-12-10T00:00:00Z",
    salary_min: float | None = None,
    salary_max: float | None = None,
    salary_period: str | None = None,
    currency: str | None = None,
    salary_is_predicted: bool = False,
) -> JobPosting:
    return JobPosting(
        id=pid,
        source=source,
        title="Data Analyst",
        company=company,
        location="Bengaluru",
        description=description,
        url=f"https://example.com/{pid}",
        created_at=created_at,
        salary_min=salary_min,
        salary_max=salary_max,
        salary_period=salary_period,
        currency=currency,
        salary_is_predicted=salary_is_predicted,
    )


def test_skill_grounding_aliases_once_per_posting_and_snippet_exclusion() -> None:
    cfg = ScoutConfig()
    adzuna_snippet = _posting("a1", source="adzuna", description="Python and SQL " + "x" * 485)
    merged_full = _posting("a2", source="adzuna", description="Python and SQL " + "x" * 600)
    jsearch_full = _posting("j1", source="jsearch", description="Use k8s, postgres, PowerBI, and py daily in production.")

    assert len(adzuna_snippet.description) == 500
    assert is_full_description(adzuna_snippet, cfg) is False
    assert is_full_description(merged_full, cfg) is True
    assert is_full_description(jsearch_full, cfg) is True

    # Hallucinated "rust" and "java" absent from text must be dropped; aliases normalized and counted once
    extracted = filter_and_normalize_posting_skills(
        ["k8s", "kubernetes", "postgres", "PowerBI", "py", "python", "rust", "java"],
        f"{jsearch_full.title}\n{jsearch_full.description}",
    )
    assert extracted == ["kubernetes", "postgresql", "power bi", "python"]

    # Bidirectional alias grounding: text says "Postgres", model returns "PostgreSQL"
    postgres_only = filter_and_normalize_posting_skills(
        ["PostgreSQL", "Kubernetes"],
        "Looking for a Data Analyst experienced with Postgres and k8s.",
    )
    assert postgres_only == ["postgresql", "kubernetes"]

    # New aliases: google big query, qliksense, sage maker
    new_aliases = filter_and_normalize_posting_skills(
        ["google big query", "qliksense", "sage maker"],
        "Experience with Google Big Query, QlikSense, and Sage Maker required.",
    )
    assert new_aliases == ["bigquery", "qlik sense", "sagemaker"]

    truncated, was_truncated = truncate_description("A" * 6500, cfg.max_description_chars_for_llm)
    assert was_truncated is True
    assert len(truncated) == 6000


def test_salary_stats_filters_predicted_non_positive_missing_currency_and_other_periods() -> None:
    postings = [
        _posting("1", salary_min=800000, salary_max=1000000, salary_period="annual", currency="INR"),  # 900k
        _posting("2", salary_min=1000000, salary_max=1200000, salary_period="year", currency="INR"),  # 1.1M
        _posting("3", salary_min=1200000, salary_max=1400000, salary_period="annual", currency="INR"),  # 1.3M
        _posting("4", salary_min=1400000, salary_max=1600000, salary_period="annual", currency="INR"),  # 1.5M
        _posting("pred", salary_min=9999999, salary_period="annual", currency="INR", salary_is_predicted=True),
        _posting("zero", salary_min=0, salary_max=0, salary_period="annual", currency="INR"),
        _posting("nocur", salary_min=900000, salary_period="annual", currency=None),
        _posting("monthly", salary_min=80000, salary_period="month", currency="INR"),
        _posting("usd", salary_min=100000, salary_period="annual", currency="USD"),
    ]

    stats, ids = compute_salary_stats(postings)
    assert stats.sample_size == 4
    assert stats.currency == "INR"
    assert stats.period == "annual"
    assert stats.median == 1200000.0
    assert stats.p25 == 1050000.0
    assert stats.p75 == 1350000.0
    assert stats.disclosure_share_pct == round((4 / 9) * 100.0, 1)
    assert stats.excluded_predicted == 1
    assert stats.excluded_non_positive == 1
    assert stats.excluded_missing_currency == 1
    assert stats.excluded_non_annual == 1
    assert stats.excluded_other_currency == 1
    assert ids == ["jsearch:1", "jsearch:2", "jsearch:3", "jsearch:4"]


def test_confidence_tiers_and_outlook_heuristic_order() -> None:
    assert confidence_for_n(30) == "High"
    assert confidence_for_n(29) == "Medium"
    assert confidence_for_n(10) == "Medium"
    assert confidence_for_n(9) == "Low"
    assert confidence_for_n(0) == "Low"

    cfg = ScoutConfig()
    assert cfg.outlook_stale_days == 21

    # 1. < 10 relevant -> Competitive, Low, default=True
    low_rating, low_conf, is_def, label, low_reason = determine_outlook(
        relevant_count=5,
        total_matches=1000,
        distinct_employers=1,
        recency=RecencyStats(dated_count=5, older_than_stale_days=5, older_than_stale_share=1.0),
        config=cfg,
    )
    assert (low_rating, low_conf, is_def, label) == (
        "Competitive",
        "Low",
        True,
        "Competitive (default, not evidenced)",
    )
    assert "relevant_count=5" in low_reason

    # 2. >= 10 relevant and >= 50% older than 21 days -> Hard to fill (checked BEFORE Competitive)
    hard_rating, hard_conf, hard_def, _, hard_reason = determine_outlook(
        relevant_count=12,
        total_matches=900,
        distinct_employers=20,
        recency=RecencyStats(dated_count=10, older_than_stale_days=5, older_than_stale_share=0.5),
        config=cfg,
    )
    assert (hard_rating, hard_conf, hard_def) == ("Hard to fill", "Medium", False)
    assert "5/10 dated postings (50.0%) are older than 21 days" in hard_reason

    # 2b. When date window was broadened past 30 days, Hard to fill age rule is skipped
    broadened_rating, _, _, _, broadened_reason = determine_outlook(
        relevant_count=12,
        total_matches=100,
        distinct_employers=5,
        recency=RecencyStats(dated_count=10, older_than_stale_days=8, older_than_stale_share=0.8),
        config=cfg,
        allow_hard_to_fill=False,
        age_rule_skip_reason="Age rule skipped because search window was broadened past 30 days.",
    )
    assert broadened_rating == "Favourable"
    assert "Age rule skipped" in broadened_reason

    # 3. < 50% stale and (total_matches >= 300 or distinct_employers >= 15) -> Competitive
    comp_rating, _, _, _, comp_reason = determine_outlook(
        relevant_count=15,
        total_matches=100,
        distinct_employers=15,
        recency=RecencyStats(dated_count=15, older_than_stale_days=2, older_than_stale_share=0.1333),
        config=cfg,
    )
    assert comp_rating == "Competitive"
    assert "distinct_employers=15" in comp_reason

    # 4. Otherwise -> Favourable
    fav_rating, fav_conf, _, _, fav_reason = determine_outlook(
        relevant_count=30,
        total_matches=120,
        distinct_employers=8,
        recency=RecencyStats(dated_count=30, older_than_stale_days=3, older_than_stale_share=0.1),
        config=cfg,
    )
    assert (fav_rating, fav_conf) == ("Favourable", "Medium")
    assert "Favourable rule fired" in fav_reason

    # Verify 21-day boundary in compute_market_analysis
    now = datetime(2026, 12, 25, 0, 0, tzinfo=timezone.utc)
    eighteen_days_ago = (now - timedelta(days=18)).isoformat()
    twenty_two_days_ago = (now - timedelta(days=22)).isoformat()
    postings_18d = [_posting(str(i), company=f"Co {i}", created_at=eighteen_days_ago) for i in range(12)]
    postings_22d = [_posting(str(i), company=f"Co {i}", created_at=twenty_two_days_ago) for i in range(12)]

    unbroadened_18d = compute_market_analysis(
        relevant_postings=postings_18d,
        skill_batches=[],
        total_matches=50,
        preferred_currency=None,
        config=cfg,
        date_window_broadened=False,
        now=now,
    )
    assert unbroadened_18d["recency"]["older_than_stale_days"] == 0
    assert unbroadened_18d["outlook_rating"] == "Favourable"

    unbroadened_22d = compute_market_analysis(
        relevant_postings=postings_22d,
        skill_batches=[],
        total_matches=50,
        preferred_currency=None,
        config=cfg,
        date_window_broadened=False,
        now=now,
    )
    assert unbroadened_22d["recency"]["older_than_stale_days"] == 12
    assert unbroadened_22d["outlook_rating"] == "Hard to fill"

    broadened_22d = compute_market_analysis(
        relevant_postings=postings_22d,
        skill_batches=[],
        total_matches=50,
        preferred_currency=None,
        config=cfg,
        date_window_broadened=True,
        now=now,
    )
    assert broadened_22d["outlook_rating"] == "Favourable"


def test_metric_registry_separate_confidence_n_and_citation_validation() -> None:
    now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    recent = (now - timedelta(days=2)).isoformat()
    # 35 postings, 12 full descriptions analysed, 3 paying postings
    postings = [
        _posting(
            str(i),
            source="jsearch" if i < 12 else "adzuna",
            company=f"Employer {i % 5}",
            description=("Python and SQL analytics " * 30) if i < 12 else ("Short snippet " * 10),
            created_at=recent,
            salary_min=1000000 if i < 3 else None,
            salary_period="annual" if i < 3 else None,
            currency="INR" if i < 3 else None,
        )
        for i in range(35)
    ]
    batch = SkillBatchResult(
        batch_index=0,
        posting_skills=[
            PostingSkills(source="jsearch", id=str(i), skills=["python", "sql"])
            for i in range(12)
        ],
        full_descriptions_analysed=12,
    )
    req = HiringRequest(role="Data Analyst", country="in", location="Bangalore")
    analysis = compute_market_analysis(
        relevant_postings=postings,
        skill_batches=[batch],
        total_matches=150,
        preferred_currency="INR",
        fallback_role=req.role,
        config=ScoutConfig(),
        using_saved_data=True,
        now=now,
    )

    assert analysis["demand_confidence"] == "High"
    assert analysis["skills_confidence"] == "Medium"
    assert analysis["salary_confidence"] == "Low"
    assert analysis["outlook_confidence"] == "Medium"
    assert "Age rule skipped for saved job data" in analysis["outlook_reason"]
    # < 5 salaries -> no salary band in recommendations
    assert analysis["recommendations"]["salary_band"] is None
    assert "< 5 minimum" in analysis["recommendations"]["salary_band_note"]
    assert analysis["recommendations"]["recommended_title"] == "Data Analyst"

    accepted, rejected = validate_insights(
        [
            NarrativeInsight(text="Python appears in 99% of postings.", metric_key="skills.top_1"),
            NarrativeInsight(text="Verified median pay is INR 1,000,000.", metric_key="salary.median"),
            NarrativeInsight(text="Hallucinated key.", metric_key="fake.metric"),
        ],
        analysis,
        req,
    )
    assert rejected == [
        "skills.top_1 (number mismatch)",
        "salary.median (number mismatch)",
        "fake.metric",
    ]
    assert len(accepted) == 2
    # skills.top_1 was replaced by clean code template with exact numbers (12/12, 100.0%)
    assert accepted[0].metric_key == "skills.top_1"
    assert "99%" not in accepted[0].text
    assert accepted[0].n == 12
    assert accepted[0].confidence == "Medium"
    assert len(accepted[0].posting_ids) == 12
    assert "Confirm with the client" in accepted[0].what_this_means
    # < 5 salaries -> median replaced by thin-pay template without quoting median
    assert accepted[1].n == 3
    assert accepted[1].confidence == "Low"
    assert accepted[1].posting_ids == ["jsearch:0", "jsearch:1", "jsearch:2"]
    assert "too thin" in accepted[1].text
    assert "1,000,000" not in accepted[1].text
    assert "Confirm the budget directly with the client" in accepted[1].what_this_means

    brief_model = build_market_brief_model(
        request=req,
        analysis=analysis,
        outlook_reason=analysis["outlook_reason"],
        executive_summary=build_executive_summary(analysis, req),
        insights=accepted,
        rejected_keys=rejected,
        run_notes=RunNotes(postings_analysed=35, full_descriptions_analysed=12),
        generated_at=now.isoformat(),
    )
    assert "too thin" in brief_model.executive_summary
    assert "1,000,000" not in brief_model.executive_summary
    md = render_market_brief_markdown(brief_model)
    assert "## Recommendations" in md
    assert "based on 12 postings" in md
    assert "**What this means:**" in md
    assert "jsearch:0" not in md
    assert "midpoint ((salary_min + salary_max) / 2" in md


def test_top_10_skills_min_2_mentions_and_recommendations_with_5_salaries() -> None:
    postings = [
        _posting(
            str(i),
            company=f"Co {i}",
            salary_min=800000 + i * 100000,
            salary_max=1000000 + i * 100000,
            salary_period="annual",
            currency="INR",
        )
        for i in range(6)
    ]
    # 12 distinct skills with >= 2 mentions + 2 skills with 1 mention
    many_skills = [f"skill_{k}" for k in range(12)]
    batch_items = []
    for idx in range(6):
        skills_for_job = list(many_skills)
        if idx == 0:
            skills_for_job.extend(["one_off_a", "one_off_b"])
        batch_items.append(PostingSkills(source="jsearch", id=str(idx), skills=skills_for_job))

    batch = SkillBatchResult(
        batch_index=0,
        posting_skills=batch_items,
        full_descriptions_analysed=6,
    )
    analysis = compute_market_analysis(
        relevant_postings=postings,
        skill_batches=[batch],
        total_matches=50,
        preferred_currency="INR",
        fallback_role="Data Analyst",
        config=ScoutConfig(),
    )

    assert len(analysis["top_skills"]) == 10
    assert all(s["posting_count"] >= 2 for s in analysis["top_skills"])
    assert analysis["recommendations"]["salary_band"] is not None
    assert len(analysis["recommendations"]["top_skills"]) == 5


def test_role_family_fallback_matching_works_for_any_role() -> None:
    phrases = ["Data Analyst"]
    assert matches_role_or_variant("Senior Financial Data Analyst", phrases) is True
    assert matches_role_or_variant("Business and Data analyst", phrases) is True
    assert matches_role_or_variant("Analyst, Data", phrases) is True
    assert matches_role_or_variant("Data Engineer", phrases) is False
    assert matches_role_or_variant("Financial Analyst", phrases) is False
    assert matches_role_or_variant("Data Scientist", phrases) is False

    nurse_phrases = ["Registered Nurse"]
    assert matches_role_or_variant("Senior Registered Nurse - ICU", nurse_phrases) is True
    assert matches_role_or_variant("Registered Dietitian", nurse_phrases) is False


def test_zero_postings_analysis_and_dedupe_preserve_order() -> None:
    analysis = compute_market_analysis(
        relevant_postings=[],
        skill_batches=[],
        total_matches=0,
        preferred_currency=None,
        config=ScoutConfig(),
    )
    assert analysis["relevant_count"] == 0
    assert analysis["salary"]["median"] is None
    assert analysis["outlook_label"] == "Competitive (default, not evidenced)"
    assert dedupe_preserve_order(["a", "b", "a", " ", "c", "b"]) == ["a", "b", "c"]


def test_config_skill_batch_size_is_five() -> None:
    assert ScoutConfig().skill_batch_size == 5


def test_skill_extraction_uses_short_keys_and_retries_missing_once() -> None:
    long_ids = [f"veryLongBase64Id_{i}_" + ("x9Q==" * 40) for i in range(3)]
    postings = [
        JobPosting(
            id=long_ids[0],
            source="jsearch",
            title="Data Analyst",
            location="Bangalore",
            description="Requires Python and SQL. " + ("d" * 600),
            url="https://example.com/0",
            salary_is_predicted=False,
        ),
        JobPosting(
            id=long_ids[1],
            source="jsearch",
            title="Data Analyst",
            location="Bangalore",
            description="Requires Tableau and Excel. " + ("d" * 600),
            url="https://example.com/1",
            salary_is_predicted=False,
        ),
        JobPosting(
            id=long_ids[2],
            source="jsearch",
            title="Data Analyst",
            location="Bangalore",
            description="Requires SQL and Power BI. " + ("d" * 600),
            url="https://example.com/2",
            salary_is_predicted=False,
        ),
    ]

    # Case A: missing p2 on first call -> retried once with p1 -> recovered
    prompts_a: list[str] = []

    def skills_recover(prompt: str) -> SkillBatchOutput:
        prompts_a.append(prompt)
        match = re.search(r"POSTINGS_JSON:\s*(\[.*\])", prompt, re.DOTALL)
        items = json.loads(match.group(1))
        if len(prompts_a) == 1:
            assert [it["key"] for it in items] == ["p1", "p2", "p3"]
            return SkillBatchOutput(
                items=[
                    ExtractedPostingSkills(key="p1", skills=["Python", "SQL"]),
                    ExtractedPostingSkills(key="p3", skills=["SQL", "Power BI"]),
                ]
            )
        assert [it["key"] for it in items] == ["p1"]
        return SkillBatchOutput(
            items=[ExtractedPostingSkills(key="p1", skills=["Tableau", "Excel"])]
        )

    cfg = ScoutConfig()
    node_a = make_extract_skills_batch_node(FakeScoutLLM(skills_fn=skills_recover), cfg)
    out_a = node_a({"batch_index": 0, "total_batches": 1, "postings": postings})
    assert len(prompts_a) == 2
    for prompt in prompts_a:
        for real_id in long_ids:
            assert real_id not in prompt
        assert '"source"' not in prompt
    batch_a: SkillBatchResult = out_a["skill_batches"][0]
    assert batch_a.missing_postings == []
    assert batch_a.full_descriptions_analysed == 3
    assert [(p.id, p.skills) for p in batch_a.posting_skills] == [
        (long_ids[0], ["python", "sql"]),
        (long_ids[1], ["tableau", "excel"]),
        (long_ids[2], ["sql", "power bi"]),
    ]

    # Case B: p2 and p3 missing on first call -> retried once, p3 still missing -> excluded from denominator
    prompts_b: list[str] = []

    def skills_still_missing(prompt: str) -> SkillBatchOutput:
        prompts_b.append(prompt)
        match = re.search(r"POSTINGS_JSON:\s*(\[.*\])", prompt, re.DOTALL)
        items = json.loads(match.group(1))
        if len(prompts_b) == 1:
            assert [it["key"] for it in items] == ["p1", "p2", "p3"]
            return SkillBatchOutput(
                items=[ExtractedPostingSkills(key="p1", skills=["Python", "SQL"])]
            )
        assert [it["key"] for it in items] == ["p1", "p2"]
        return SkillBatchOutput(
            items=[ExtractedPostingSkills(key="p1", skills=["Tableau"])]
        )

    node_b = make_extract_skills_batch_node(
        FakeScoutLLM(skills_fn=skills_still_missing), cfg
    )
    out_b = node_b({"batch_index": 0, "total_batches": 1, "postings": postings})
    assert len(prompts_b) == 2  # retried only once
    batch_b: SkillBatchResult = out_b["skill_batches"][0]
    assert batch_b.missing_postings == [f"jsearch:{long_ids[2]}"]
    assert batch_b.full_descriptions_analysed == 2
    assert len(batch_b.posting_skills) == 2

    analyse = make_analyse_node(cfg)
    analysed = analyse(
        {
            "request": HiringRequest(role="Data Analyst", country="in", location="Bangalore"),
            "postings": postings,
            "relevant_postings": postings,
            "skill_batches": [batch_b],
        }
    )
    metrics = analysed["analysis_metrics"]
    assert metrics["full_descriptions_analysed"] == 2
    assert metrics["missing_skill_postings"] == 1
    assert metrics["missing_skill_posting_ids"] == [f"jsearch:{long_ids[2]}"]
    assert len(metrics["per_posting_skills"]) == 2
    assert any("missing from skill extraction after 1 retry" in a for a in analysed["assumptions"])


def test_tied_top_skills_and_money_formatting_in_summary_and_insights() -> None:
    postings = [
        JobPosting(
            id=f"p{i}",
            source="jsearch",
            title="Data Analyst",
            location="Bangalore",
            description="Python SQL " + ("d" * 600),
            url=f"https://example.com/{i}",
            salary_min=825000,
            salary_max=825000,
            salary_period="annual",
            currency="INR",
            salary_is_predicted=False,
        )
        for i in range(5)
    ]
    batch = SkillBatchResult(
        batch_index=0,
        posting_skills=[
            PostingSkills(source="jsearch", id="p0", skills=["Python", "SQL"]),
            PostingSkills(source="jsearch", id="p1", skills=["Python", "SQL"]),
            PostingSkills(source="jsearch", id="p2", skills=[]),
            PostingSkills(source="jsearch", id="p3", skills=[]),
            PostingSkills(source="jsearch", id="p4", skills=[]),
        ],
        full_descriptions_analysed=5,
    )
    analysis = compute_market_analysis(
        relevant_postings=postings,
        skill_batches=[batch],
        total_matches=40,
        preferred_currency="INR",
        fallback_role="Data Analyst",
        config=ScoutConfig(),
    )
    req = HiringRequest(role="Data Analyst", country="in", location="Bangalore", currency="INR")
    summary = build_executive_summary(analysis, req)
    assert "INR 825,000" in summary

    templated = build_template_insights(analysis, req)
    skills_insight = next(i for i in templated if i.metric_key == "skills.top_1")
    salary_insight = next(i for i in templated if i.metric_key == "salary.median")
    assert "each appear in 40.0%" in skills_insight.text
    assert "share a" not in skills_insight.text
    assert "INR 825,000" in salary_insight.text


def test_per_posting_skills_in_json_only_not_markdown() -> None:
    analysis = compute_market_analysis(
        relevant_postings=[
            JobPosting(
                id="traceable_secret_id_999",
                source="jsearch",
                title="Data Analyst",
                location="Bangalore",
                description="Python SQL " + ("d" * 600),
                url="https://example.com/1",
                salary_is_predicted=False,
            )
        ],
        skill_batches=[
            SkillBatchResult(
                batch_index=0,
                posting_skills=[
                    PostingSkills(
                        source="jsearch",
                        id="traceable_secret_id_999",
                        skills=["Python", "SQL"],
                    )
                ],
                full_descriptions_analysed=1,
            )
        ],
        total_matches=10,
        preferred_currency="INR",
        fallback_role="Data Analyst",
        config=ScoutConfig(),
    )
    brief = build_market_brief_model(
        request=HiringRequest(role="Data Analyst", country="in", location="Bangalore"),
        analysis=analysis,
        outlook_reason=analysis["outlook_reason"],
        executive_summary="Summary",
        insights=[],
        rejected_keys=[],
        run_notes=RunNotes(full_descriptions_analysed=1),
        generated_at="2026-12-14T00:00:00+00:00",
    )
    json_str = brief.model_dump_json()
    md_str = render_market_brief_markdown(brief)
    assert "per_posting_skills" in json_str
    assert "traceable_secret_id_999" in json_str
    assert "per_posting_skills" not in md_str
    assert "traceable_secret_id_999" not in md_str


def test_role_title_and_variants_excluded_without_dropping_single_words() -> None:
    excluded = build_excluded_role_terms(
        role="Python Developer",
        title_variants=["Senior Python Developer", "Backend Python Developer"],
    )
    assert "python developer" in excluded
    assert "senior python developer" in excluded
    assert "python" not in excluded

    filtered = filter_and_normalize_posting_skills(
        ["Python Developer", "Senior Python Developer", "Python", "SQL", "PostgreSQL"],
        "Hiring Senior Python Developer with Python, SQL, PostgreSQL.",
        excluded_terms=excluded,
    )
    assert filtered == ["python", "sql", "postgresql"]

    postings = [
        _posting(f"p{i}", description="Data Analyst with Python and SQL " + ("x" * 600))
        for i in range(4)
    ]
    batch = SkillBatchResult(
        batch_index=0,
        posting_skills=[
            PostingSkills(source="jsearch", id=f"p{i}", skills=["Data Analyst", "Business Data Analyst", "SQL", "Python"])
            for i in range(4)
        ],
        full_descriptions_analysed=4,
    )
    analysis = compute_market_analysis(
        relevant_postings=postings,
        skill_batches=[batch],
        total_matches=40,
        preferred_currency="INR",
        fallback_role="Data Analyst",
        excluded_role_phrases=["Data Analyst", "Business Data Analyst"],
        config=ScoutConfig(),
    )
    skill_names = [s["skill"] for s in analysis["top_skills"]]
    assert "data analyst" not in skill_names
    assert "business data analyst" not in skill_names
    assert "sql" in skill_names
    assert "python" in skill_names


def test_outlook_confidence_capped_at_medium_and_stale_phrase_rejected() -> None:
    now = datetime(2026, 12, 14, 0, 0, tzinfo=timezone.utc)
    postings = [
        _posting(
            f"p{i}",
            company=f"Co {i}",
            created_at=(now - timedelta(days=25 if i < 9 else 3)).isoformat(),
        )
        for i in range(55)
    ]
    analysis = compute_market_analysis(
        relevant_postings=postings,
        skill_batches=[],
        total_matches=197,
        preferred_currency="INR",
        fallback_role="Data Analyst",
        config=ScoutConfig(),
        now=now,
    )
    assert analysis["demand_confidence"] == "High"
    assert analysis["outlook_confidence"] == "Medium"

    accepted, rejected = validate_insights(
        [
            NarrativeInsight(
                text="There are 9 postings older than the stale days threshold.",
                metric_key="recency.older_than_stale_days",
            )
        ],
        analysis,
        HiringRequest(role="Data Analyst", country="in", location="Bangalore"),
    )
    assert rejected == ["recency.older_than_stale_days (vague stale wording)"]
    assert len(accepted) == 1
    assert "older than 21 days" in accepted[0].text
    assert "stale days" not in accepted[0].text.lower()
    assert "within 21 days" in accepted[0].what_this_means


def test_seniority_level_matching_rejects_mismatch_keeps_unstated() -> None:
    assert is_seniority_compatible("Senior Java Developer", "Senior") is True
    assert is_seniority_compatible("Sr. Java Developer", "Senior") is True
    assert is_seniority_compatible("Java Developer", "Senior") is True
    assert is_seniority_compatible("Junior Java Developer", "Senior") is False
    assert is_seniority_compatible("Java Developer Intern", "Senior") is False
    assert is_seniority_compatible("Mid-Level Java Developer", "Senior") is False
    assert is_seniority_compatible("Entry Level Java Developer", "Senior") is False

    phrases = ["Senior Java Developer"]
    assert matches_role_or_variant("Java Developer", phrases, seniority="Senior") is True
    assert matches_role_or_variant("Senior Java Developer", phrases, seniority="Senior") is True
    assert matches_role_or_variant("Junior Java Developer", phrases, seniority="Senior") is False
    assert matches_role_or_variant("Senior Java Developer", ["Junior Java Developer"], seniority="Junior") is False


def test_currency_mismatch_reports_local_currency_without_dropping_salaries() -> None:
    postings = [
        _posting(
            f"p{i}",
            salary_min=1_000_000,
            salary_max=1_000_000,
            currency="INR",
            salary_period="annual",
        )
        for i in range(6)
    ]
    req = HiringRequest(
        role="Data Analyst",
        country="in",
        location="Bangalore",
        currency="USD",
    )
    analyse = make_analyse_node(ScoutConfig())
    analysed = analyse(
        {
            "request": req,
            "postings": postings,
            "relevant_postings": postings,
            "skill_batches": [],
        }
    )
    metrics = analysed["analysis_metrics"]
    assert metrics["salary"]["sample_size"] == 6
    assert metrics["salary"]["currency"] == "INR"
    assert metrics["salary"]["requested_currency"] == "USD"
    assert metrics["salary"]["median"] == 1_000_000.0
    assert any(
        "Requested currency USD differed from disclosed posting currency (INR)" in a
        and "no currency conversion" in a
        for a in analysed["assumptions"]
    )

    summary = build_executive_summary(metrics, req)
    assert "INR 1,000,000" in summary
    assert "requested USD, no conversion" in summary

    templated = build_template_insights(metrics, req)
    sal_insight = next(i for i in templated if i.metric_key == "salary.median")
    assert "INR 1,000,000" in sal_insight.text
    assert "no currency conversion" in sal_insight.text

    brief = build_market_brief_model(
        request=req,
        analysis=metrics,
        outlook_reason=metrics["outlook_reason"],
        executive_summary=summary,
        insights=templated,
        rejected_keys=[],
        run_notes=RunNotes(postings_analysed=6, assumptions=analysed["assumptions"]),
        generated_at="2026-12-14T00:00:00+00:00",
    )
    md = render_market_brief_markdown(brief)
    assert "**Currency note:** Requested USD, which differed from disclosed postings; reported in local INR with no currency conversion." in md
