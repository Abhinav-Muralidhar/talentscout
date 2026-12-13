"""Single-call live smoke script for Groq structured output (user-run only)."""

from dotenv import load_dotenv

from scout.config import ScoutConfig
from scout.schemas import AssessmentOutput
from scout.services.llm import create_groq_llm


def main() -> None:
    """Make one live structured-output call against Groq openai/gpt-oss-120b."""
    load_dotenv()
    config = ScoutConfig()
    llm = create_groq_llm(config)
    structured = llm.with_structured_output(AssessmentOutput)
    result = structured.invoke(
        "Extract role, country (2-letter), location, and location_scope from: "
        "'Data Analyst in Bangalore, India'"
    )
    print(f"Groq model: {config.groq_model}")
    print(f"Structured output: {result.model_dump()}")


if __name__ == "__main__":
    main()
