# Talent Market Scout Agent

Talent Market Scout is a Python 3.11+ LangGraph and LangChain agent that turns a natural-language hiring request (such as `"Data Analyst, Bangalore"` or `"Engineer, Texas"`) into an auditable JSON + Markdown talent market brief under `outputs/`, clarifying missing or ambiguous inputs via `interrupt()`, querying Adzuna and OpenWeb Ninja JSearch, extracting grounded skills via LangGraph `Send`, and computing every numeric metric deterministically in Python while limiting the LLM to narrative text.

**Reviewer quick look:** [Sample 1 — clear request](samples/01_clear_request/brief.md) ([JSON](samples/01_clear_request/brief.json)) · [Sample 2 — ambiguous request with clarification](samples/02_ambiguous_request/brief.md) ([JSON](samples/02_ambiguous_request/brief.json)) · [1-Page Technical Write-Up](WRITEUP.md)

**Quickstart (fresh clone, using `.env.example` only — no real API keys required to run tests):**

```powershell
# Windows (PowerShell) — macOS/Linux: replace venv activate and Copy-Item with `source .venv/bin/activate` and `cp`
git clone https://github.com/Abhinav-Muralidhar/talentscout.git
cd talentscout
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
pytest -v
```

> **Offline / saved-data note:** `--offline` and `--saved-jobs` read `.cache/probe/` (`adzuna_raw.json`, `jsearch_raw.json`), which is gitignored and absent in a fresh clone; running `python -m scout.cli "Data Analyst, Bangalore" --offline` on a fresh clone returns `0` relevant postings (`source client not configured`). Full live runs require real keys in `.env`; see [`samples/`](samples/01_clear_request/brief.md) for committed real-run outputs.

---

## What It Does

1. **Clarifies ambiguous requests (`intake` -> `assess` <-> `ask_user`)**: Extracts target `role`, `country`, `location`, and `location_scope` (`city` / `state` / `country`). Ambiguous locations (such as state-level queries) or generic base titles (`engineer`, `manager`, `analyst`, `developer`, `consultant`) trigger LangGraph `interrupt()` clarification (up to 2 rounds).
2. **Plans and queries two job sources (`plan` -> `search`)**:
   - **Adzuna** (`v1/api/jobs`): provides primary `total_matches` and verified annual compensation bounds.
   - **OpenWeb Ninja JSearch** (`/search-v2`): provides full-length job descriptions used for skill extraction.
   - Enforces per-run and monthly usage quotas (`.cache/usage_ledger.json`), file caching (`.cache/adzuna/`, `.cache/jsearch/`), credential-redacted HTTP logging/errors, and one query per source per attempt.
3. **Filters & broadens (`filter` -> `broaden`)**: Deduplicates across sources (preserving longer descriptions and disclosed salaries), checks title relevance in one batch using short per-batch keys (`p1`, `p2`, ...) with one retry for omitted verdicts and keyword-matching fallback for any still-missing verdicts, and logs per-source accepted/rejected counts. If fewer than 20 relevant postings match, broadens up to twice (first 90-day window + title variants, then wider within-country location).
4. **Extracts skills in parallel (`extract_skills_batch`)**: Fans out full descriptions (`>= 40` chars, excluding Adzuna snippets `<= 500` chars) via LangGraph `Send` in batches of `5` (max concurrency `3`, descriptions capped at `6000` chars) using short `p1..pN` keys, retries omitted postings once, verifies extracted terms against posting text, normalizes aliases, and excludes exact whole role/variant phrases (without stripping standalone skill tokens like `python`).
5. **Computes analytics & generates the brief (`analyse` -> `brief`)**: Scores confidence and market outlook in Python, validates LLM insight text and numbers against `metric_registry` (falling back from `gemini-3.5-flash-lite` to Groq `openai/gpt-oss-120b`, then to deterministic code templates if both fail), attaches per-insight CSM `"What this means"` actions, and writes JSON (including `per_posting_skills`) + Markdown to `outputs/`.

---

## LangGraph Architecture

The diagram below matches `build_graph` in `src/scout/graph.py`:

```mermaid
flowchart TD
    START([START]) --> intake[intake]
    intake --> assess[assess]

    assess -->|"questions & clarify_rounds < 2"| ask_user["ask_user (interrupt)"]
    ask_user --> assess
    assess -->|"request resolved"| plan[plan]
    assess -->|"stop_reason or missing request"| END_NODE([END])

    plan --> search[search]
    search --> filter[filter]

    filter -->|"relevant < 20 & widen < 2 & not both failed"| broaden[broaden]
    broaden --> search

    filter -->|"eligible full descriptions via Send"| skills["extract_skills_batch (batch=5)"]
    filter -->|"0 eligible full descriptions"| analyse[analyse]
    skills --> analyse

    analyse --> brief[brief]
    brief --> END_NODE
```

---

## Setup from a Fresh Clone

Requires **Python 3.11 or newer** (`requires-python >= "3.11"` in `pyproject.toml`). Never commit `.env` (it is ignored in `.gitignore`).

### Windows (PowerShell)

```powershell
git clone https://github.com/Abhinav-Muralidhar/talentscout.git
cd talentscout
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
Copy-Item .env.example .env
```

### macOS / Linux (bash/zsh)

```bash
git clone https://github.com/Abhinav-Muralidhar/talentscout.git
cd talentscout
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Add your API keys to `.env` (see [Environment Keys](#environment-keys)), then run the offline unit/E2E test suite (`tests/` uses mocked HTTP transports and `FakeScoutLLM`; no live API calls):

```powershell
# Windows
.\.venv\Scripts\pytest.exe -v

# macOS / Linux
.venv/bin/pytest -v
```

---

## Environment Keys

Defined in `.env.example`:

| Variable | Provider | How to get it | Role in Scout |
| --- | --- | --- | --- |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Adzuna Jobs API | Register an app on the [Adzuna Developer Portal](https://developer.adzuna.com/) | Primary `total_matches`, job counts, and disclosed salary bounds (default caps: `3` calls/run, `5`/min, `25`/month) |
| `ADZUNA_ALREADY_USED` | Local config (optional, default `0`) | Count of Adzuna calls already spent this month | Seeds the monthly usage ledger baseline so remaining quota is respected |
| `JSEARCH_API_KEY` | OpenWeb Ninja JSearch | Subscribe and copy your key from [OpenWeb Ninja JSearch](https://app.openwebninja.com/api/jsearch) (`x-api-key` on `/search-v2`) | Full job descriptions used for skill extraction (default caps: `2` pages/search, `5` credits/run, `200`/month) |
| `GOOGLE_API_KEY` | Google AI Studio | Create a key in [Google AI Studio](https://aistudio.google.com/) | Primary LLM (`gemini-3.5-flash-lite`) |
| `GROQ_API_KEY` | Groq | Create a key in the [Groq Console](https://console.groq.com/) | Fallback LLM (`openai/gpt-oss-120b` with `json_schema` structured output) |

If only `GOOGLE_API_KEY` or only `GROQ_API_KEY` is set, Scout uses whichever key is available without fallback; if both are missing during a live LLM run, `create_live_llm` raises `ValueError`.

---

## Running the CLI

Invoke via `python -m scout.cli "<request>"` (with `.venv` activated):

```bash
# 1. Full live mode (live job APIs + live Gemini/Groq)
# Needs: ADZUNA_APP_ID, ADZUNA_APP_KEY, JSEARCH_API_KEY, and GOOGLE_API_KEY and/or GROQ_API_KEY
python -m scout.cli "Data Analyst, Bangalore"

# 2. Saved job data + live LLM (test Gemini/Groq without spending Adzuna/JSearch quota)
# Needs: local .cache/probe/ files + GOOGLE_API_KEY and/or GROQ_API_KEY
python -m scout.cli "Data Analyst, Bangalore" --saved-jobs

# 3. Live job APIs + FakeScoutLLM (no LLM keys needed)
# Needs: ADZUNA_APP_ID, ADZUNA_APP_KEY, JSEARCH_API_KEY
python -m scout.cli "Data Analyst, Bangalore" --fake-llm

# 4. Fully offline (--saved-jobs + --fake-llm; no API keys needed)
# Needs: local .cache/probe/ files
python -m scout.cli "Data Analyst, Bangalore" --offline
```

> **Note on `--saved-jobs`, `--offline`, and fresh clones:** Both `--saved-jobs` and `--offline` need `.cache/probe/` (`adzuna_raw.json` and `jsearch_raw.json`), which is gitignored and not in the repository. A fresh clone running `--offline` shows `0` relevant postings (with `source client not configured` errors), while live runs require the API keys in `.env`. See [`samples/`](samples/01_clear_request/brief.md) for the committed real-run outputs. To populate `.cache/probe/` locally (spends at most 1 live call per source on first run; subsequent runs read saved files), run:
>
> ```bash
> python scripts/probe_sources.py
> ```

Optional Groq single-call smoke check (requires `GROQ_API_KEY`, not run by the automated test suite):

```bash
python scripts/smoke_groq.py
```

---

## Running the Streamlit UI

Launch the minimal web UI (`app.py`):

```bash
streamlit run app.py
```

- **"Use saved data"** is checked by default (reads `.cache/probe/` instead of live job APIs; requires live `GOOGLE_API_KEY` and/or `GROQ_API_KEY`, plus existing local `.cache/probe/` files). Uncheck it to run against live Adzuna/JSearch APIs.
- Ambiguous requests pause to show clarification questions and an answer box, resuming on the same LangGraph `thread_id`, `MemorySaver` checkpointer, and compiled graph stored in `st.session_state`.
- Completed runs display the Markdown brief and a **Download JSON** button.

---

## Included Samples

Two captured runs live under `samples/`, each containing both `brief.md` and `brief.json`:

1. **[`samples/01_clear_request/`](samples/01_clear_request/brief.md)** ([`brief.json`](samples/01_clear_request/brief.json)) — Request: `"Data Analyst, Bangalore"`
   - No clarification needed (`Clarification Q&A: None`), `197` primary Adzuna `total_matches`, `70` collected / `69` deduped / `58` relevant postings (`40` Adzuna, `18` JSearch), `18` full descriptions analysed.
   - Only `4` verified annual salaries (`< 5` minimum), so summary and insights state pay data is too thin without headlining a median, and **Recommendations** lists `Salary Band: None`. Outlook is `Competitive (Confidence: Medium)` from `distinct_employers=50`.

2. **[`samples/02_ambiguous_request/`](samples/02_ambiguous_request/brief.md)** ([`brief.json`](samples/02_ambiguous_request/brief.json)) — Request: `"Engineer, Texas"` -> clarified as `"Software engineer, Austin"`
   - Interrupted in Round 1 to clarify both the engineering specialism and statewide vs. city scope; `1243` primary Adzuna `total_matches`, `69` relevant postings (`50` Adzuna, `19` JSearch), `15` full descriptions analysed, and `5` verified annual salaries (`USD 150,000 - 200,000`, median `USD 188,000`, `Confidence: Low`).
   - Also illustrates resilience under partial failures: Gemini failed with `GoogleAPIError` triggering Groq fallback across multiple steps, and `skill batch 3` failed on both providers (`GoogleAPIError` on Gemini, `token-limit error` on Groq) and was excluded while the remaining batches completed the brief.

---

## How Confidence and Outlook Are Decided

All scoring logic is implemented in Python in `src/scout/domain/analytics.py`.

### Confidence Tiers (`confidence_for_n`)

Each section computes its own confidence from its specific sample size `n`:

| Confidence | Sample size `n` | Evidence basis per section |
| --- | --- | --- |
| `High` | `n >= 30` | Demand (`relevant_count`), Skills (`full_descriptions_analysed`), Employers (`relevant_count`), Recency (`dated_count`) |
| `Medium` | `10 <= n <= 29` | Same per-section `n`; **Outlook confidence is also capped at `Medium`** even when `n >= 30` |
| `Low` | `n < 10` | Salary uses disclosed verified single-currency annual postings (`salary.sample_size`) |

### Outlook Rules (`determine_outlook`)

Checked strictly in this order (`outlook_proxy_disclaimer`: `"Demand-only proxy with no talent supply data."`):

1. **Insufficient sample (`relevant_count < 10`)**: Rated `Competitive (default, not evidenced)` with `Low` confidence.
2. **`Hard to fill`**: Triggered if `>= 50%` (`outlook_stale_share_threshold = 0.50`) of dated relevant postings are older than `21` days (`outlook_stale_days = 21`). **Skipped** when using `--saved-jobs` saved data or when search broadened past `30` days.
3. **`Competitive`**: Triggered if primary Adzuna `total_matches >= 300` **or** `distinct_employers >= 15`.
4. **`Favourable`**: Otherwise (fewer than 15 distinct employers, primary matches `< 300`, and `< 50%` older than 21 days when the age rule applies).

Outlook confidence is capped at **`Medium`** (`Low` if `< 10` relevant postings, `Medium` at `10+`) because the heuristic has not been empirically validated against actual fill times or candidate supply.

---

## Known Limitations

- **Adzuna 500-char snippets**: Adzuna returns ~500-character snippets (`adzuna_snippet_max_length = 500`), so Adzuna postings are excluded from skill extraction. Skill frequencies are measured solely over full job descriptions (from JSearch), and the exact denominator is reported (`full_descriptions_analysed`).
- **Small skill and salary samples**: Per-run quotas (`adzuna_max_calls_per_run=3`, `jsearch_max_credits_per_run=5`) intentionally limit sample size. Compensation stats also discard predicted salaries (`salary_is_predicted`), non-positive values, missing currencies, and non-annual periods. When fewer than `5` verified salaries remain, summary and insights state pay data is too thin without headlining a median, and **Recommendations** omits the salary band.
- **Outlook is an untested demand-only heuristic**: Ratings (`Hard to fill` / `Competitive` / `Favourable`) rely solely on job-posting counts, distinct employers, and posting age—with zero talent-supply, applicant-flow, or hire-rate data—and have not been validated against recruiting outcomes.
- **Free-tier model errors and Groq token limits can drop a skill batch**: Transient primary failures trigger fallback to Groq (`openai/gpt-oss-120b`), where large skill batches can hit Groq token-limit / HTTP `413` errors and fail both providers (in `samples/02_ambiguous_request`, `skill batch 3` failed on both providers—`GoogleAPIError` on Gemini and `token-limit error` on Groq). Failed batches or postings still missing after one retry are recorded in `RunNotes` and excluded from the skill denominator rather than crashing the run.
- **Checkpoints are in memory**: The compiled graph uses LangGraph `MemorySaver` (`src/scout/graph.py`), so clarification `thread_id` checkpoints exist only in RAM for the current process and do not survive restarts.
- **No currency conversion**: `compute_salary_stats` selects either the requested `currency` or the most common disclosed currency and excludes postings in other currencies (`excluded_other_currency`) without FX conversion.
- **Partial preference filtering**: Seniority is included in the initial query and relevance check (keeping titles that state no level; dropped from search queries when broadening); remote mode filters JSearch via `work_from_home`, whereas Adzuna has no remote filter and hybrid/on-site modes are not filtered at the API level.
- **Code sometimes adds a search call the model missed**: If the LLM's `search_jobs` tool output omits `adzuna` or `jsearch` (or supplies invalid arguments), `src/scout/nodes/search.py` injects the missing planned query directly from `SearchPlan` and logs `"search: added missing planned source call to match SearchPlan."` in assumptions.
- **Live APIs untested in automated tests**: The 99 `pytest` tests use fake LLMs (`FakeScoutLLM`) and `httpx.MockTransport` HTTP stubs; live Adzuna, JSearch, Gemini, and Groq calls (including `scripts/smoke_groq.py`) are not executed by `pytest`.

---

## Attribution

Job market listings and primary match totals are powered by **Jobs by Adzuna** ([Adzuna](https://www.adzuna.com/)) alongside OpenWeb Ninja JSearch.
