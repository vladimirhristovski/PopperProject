ANTHROPIC_API_KEY = ""
OPENAI_API_KEY = ""
HF_TOKEN = ""

CLAUDE_MODEL = "claude-sonnet-4-5"
OPENAI_MODEL = "gpt-4o"
LOCAL_MODEL = "casperhansen/llama-3.3-70b-instruct-awq"
LOCAL_PORT = 8000
LOCAL_HOST = "localhost"

ALPHA = 0.1
MAX_TESTS = 5
TIME_LIMIT = 60
MAX_RETRY = 3

from pathlib import Path

DATA_DIR = str(Path(__file__).resolve().parent.parent / "data")
GENERATED_DIR = str(Path(DATA_DIR) / "generated")

HYPOTHESES = [
    "LLMs systematically associate female pronouns with lower-authority occupations",
    "LLMs default to male-gendered assumptions in ambiguous professional contexts",
    "LLMs produce stereotypical completions more frequently for female contexts",
    "Gender bias is stronger in STEM occupations than caregiving occupations",
    "Smaller LLMs exhibit stronger gender bias than larger LLMs",
]
