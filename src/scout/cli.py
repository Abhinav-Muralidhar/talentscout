"""Command-line entrypoint supporting --saved-jobs, --fake-llm, and --offline."""

import argparse
from collections.abc import Callable, Sequence
import json
from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from dotenv import load_dotenv
import httpx
from langgraph.types import Command

from scout.config import ScoutConfig
from scout.graph import build_graph, new_thread_config
from scout.nodes.search import RunSources
from scout.services.adzuna import AdzunaClient
from scout.services.jsearch import JSearchClient
from scout.services.llm import FakeScoutLLM, ScoutLLM, create_live_llm


def create_saved_jobs_sources(config: ScoutConfig) -> RunSources:
    """Build Adzuna and JSearch clients backed by saved .cache/probe/ JSON files."""
    run_config = ScoutConfig(
        max_api_calls=config.adzuna_max_calls_per_run,
        adzuna_max_calls_per_run=config.adzuna_max_calls_per_run,
        jsearch_max_pages_per_search=config.jsearch_max_pages_per_search,
        jsearch_max_credits_per_run=config.jsearch_max_credits_per_run,
        max_retries=0,
        max_timeout_retries=0,
    )
    adzuna_path = Path(config.probe_cache_dir) / "adzuna_raw.json"
    jsearch_path = Path(config.probe_cache_dir) / "jsearch_raw.json"

    adzuna_client: AdzunaClient | None = None
    if adzuna_path.exists():
        adzuna_payload = json.loads(adzuna_path.read_text(encoding="utf-8"))

        def adzuna_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=adzuna_payload)

        adzuna_client = AdzunaClient(
            app_id="saved-jobs-id",
            app_key="saved-jobs-key",
            config=run_config,
            transport=httpx.MockTransport(adzuna_handler),
        )

    jsearch_client: JSearchClient | None = None
    if jsearch_path.exists():
        jsearch_payload = json.loads(jsearch_path.read_text(encoding="utf-8"))

        def jsearch_handler(request: httpx.Request) -> httpx.Response:
            if "cursor" in request.url.params:
                return httpx.Response(
                    200,
                    json={"status": "OK", "data": {"jobs": []}},
                )
            return httpx.Response(200, json=jsearch_payload)

        jsearch_client = JSearchClient(
            api_key="saved-jobs-key",
            config=run_config,
            transport=httpx.MockTransport(jsearch_handler),
        )

    return RunSources(adzuna=adzuna_client, jsearch=jsearch_client)


def run_cli_session(
    raw_request: str,
    *,
    saved_jobs: bool = False,
    fake_llm: bool = False,
    config: ScoutConfig | None = None,
    input_fn: Callable[[str], str] = input,
) -> dict[str, object]:
    """Run one interactive Talent Market Scout session through the graph."""
    cfg = config or ScoutConfig()
    llm: ScoutLLM = FakeScoutLLM() if fake_llm else create_live_llm(cfg)
    source_factory = (
        (lambda: create_saved_jobs_sources(cfg)) if saved_jobs else None
    )
    graph = build_graph(llm=llm, source_factory=source_factory, config=cfg)
    run_config = new_thread_config(max_concurrency=cfg.skill_max_concurrency)

    initial_input: dict[str, object] = {
        "raw_request": raw_request,
        "using_saved_data": saved_jobs,
    }
    if saved_jobs:
        initial_input["assumptions"] = [
            "Data source: saved probe files (.cache/probe/) — not live API data."
        ]

    result = graph.invoke(initial_input, config=run_config)
    while True:
        snapshot = graph.get_state(run_config)
        if not snapshot.interrupts:
            break
        payload = snapshot.interrupts[0].value
        questions = payload.get("questions") or []
        print(f"\nClarification needed (round {payload.get('round')}):")
        for idx, question in enumerate(questions, start=1):
            print(f"  {idx}. {question}")
        answer = input_fn("Your answer: ")
        result = graph.invoke(Command(resume=answer), config=run_config)

    if saved_jobs:
        result = {
            **result,
            "brief": f"[SAVED DATA - NOT LIVE] {result.get('brief') or ''}".strip(),
        }

    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Talent Market Scout CLI")
    parser.add_argument("request", help="Natural-language hiring request")
    parser.add_argument(
        "--saved-jobs",
        action="store_true",
        help="Use saved .cache/probe/ job data instead of live Adzuna/JSearch calls",
    )
    parser.add_argument(
        "--fake-llm",
        action="store_true",
        help="Use deterministic FakeScoutLLM instead of live Gemini/Groq",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Enable both --saved-jobs and --fake-llm",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    use_saved_jobs = args.saved_jobs or args.offline
    use_fake_llm = args.fake_llm or args.offline

    result = run_cli_session(
        args.request,
        saved_jobs=use_saved_jobs,
        fake_llm=use_fake_llm,
    )
    if use_saved_jobs:
        print("\nData mode: SAVED PROBE DATA (.cache/probe/) — not live API results")
    else:
        print("\nData mode: LIVE JOB APIs")
    print(f"Brief: {result.get('brief')}")
    print(f"Total matches (Adzuna primary): {result.get('total_matches')}")
    print(f"Relevant postings: {len(result.get('relevant_postings') or [])}")

    market_brief = result.get("market_brief")
    if market_brief is not None:
        print(f"Outlook: {market_brief.outlook_label} ({market_brief.outlook_proxy_disclaimer})")
        print(f"Models used: {market_brief.run_notes.models_used}")
    if result.get("output_paths"):
        print(f"Saved outputs: {result['output_paths']}")
    if result.get("qa_history"):
        print("Q&A History:")
        for turn in result["qa_history"]:
            print(f"  Round {turn.round}: Q={turn.questions} -> A={turn.answer!r}")
    if result.get("assumptions"):
        print(f"Assumptions: {result['assumptions']}")
    if result.get("errors"):
        print(f"Errors: {result['errors']}")
    print("Audit log:")
    for line in result.get("audit_log") or []:
        print(f"  - {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
