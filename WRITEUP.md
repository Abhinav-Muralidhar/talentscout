# Talent Market Scout — Technical Design Note

## 1. Architecture
I built Talent Market Scout as a deterministic-analytics LangGraph `StateGraph` backed by a typed `GraphState`: `intake -> assess <-> ask_user -> plan -> search -> filter <-> broaden -> extract_skills_batch (via Send) -> analyse -> brief`. `GraphState` uses a custom `merge_postings_by_id` reducer keyed on `(source, id)` plus `operator.add` append reducers for `qa_history`, `skill_batches`, `assumptions`, `errors`, and `audit_log`.

My core rule is **LLM for language, Python for numbers**. Python computes deduplication, annual medians/P25-P75, skill frequencies, recency buckets, confidence tiers, outlook ratings, and `"What this means"` actions. The LLM writes narrative only, citing a `metric_key`; `validate_insights` verifies every number against `allowed_numbers` and swaps mismatches with code templates.

Because Adzuna returns `total_matches` and annual salaries with 500-character snippets while OpenWeb Ninja JSearch provides full descriptions without market totals, `search` binds a validated `@tool search_jobs` across both sources and excludes Adzuna snippets from the skill denominator (`full_descriptions_analysed`). When fewer than 20 relevant postings match, `broaden` retries up to twice.

## 2. Human-in-the-Loop
`assess` parses `HiringRequest` (`role`, `country`, `location`, `location_scope`, `seniority`, `work_mode`, `currency`) and checks deterministic guards for generic titles (`engineer`, `manager`, `analyst`, `developer`, `consultant`), missing locations (e.g., `"Senior Java Developer, remote"`), and state-scope ambiguity. `_route_after_assess` routes gaps to `ask_user`, which calls LangGraph `interrupt()` with `MemorySaver` + `thread_id` and resumes via `Command(resume=...)`.

`ask_user` contains no LLM call or side effects because LangGraph re-runs an interrupted node from line 1 upon resume; keeping `ask_user` pure prevents duplicate model calls. `assess` persists `resolved_fields` across rounds so earlier fields are never lost, skips already-asked topics, and stops or proceeds with recorded assumptions after `max_clarify_rounds=2`.

## 3. Failure Modes
- **Silent ID drop bug:** Even with all unit tests passing on mocks, a live cached rerun dropped from 55 relevant jobs to 40 (and 17 full descriptions to 1) because `filter` sent JSearch's ~400-character job IDs (long encoded strings) to the LLM, silently rejecting omitted or altered IDs. The skill-extraction node already used short per-batch keys; the filter node did not. I applied the same pattern to filter (short keys mapped back in Python), added one retry for omitted verdicts, a title-keyword fallback for any still unresolved, and per-source logging. The rerun recovered to 58 relevant postings and 18 full descriptions.
- **Rate limits and token caps:** Under `FallbackScoutLLM`, any Gemini (`gemini-3.5-flash-lite`) failure falls back to Groq (`openai/gpt-oss-120b` via `json_schema`). In Sample 2, one skill batch failed on both providers (Gemini API error, Groq token-limit error); it was excluded from the skill counts and flagged in the brief. If both models fail on narrative generation, a template brief is written.
- **Data and heuristic limits:** Small quotas (`3` Adzuna calls, `5` JSearch credits) yield thin salary samples (`< 5` salaries omit medians and bands), skill counts varied between runs of the same query, Market Outlook is an untested demand-only proxy with no supply data (confidence capped at `Medium`), `MemorySaver` lives in RAM only, and cross-currency conversion is unimplemented.

## 4. What's Next
I would add a 20–30 posting hand-labelled dataset to measure relevance and skill precision/recall, replace `MemorySaver` with a SQLite/Postgres checkpointer, add a second salary source with FX normalization, and calibrate outlook thresholds against real time-to-fill data.

---
*First LangGraph project. Built with AI coding assistance (Antigravity); I reviewed, debugged and tested every component.*
