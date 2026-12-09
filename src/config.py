"""Shared paths, seed and label list."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
KAGGLE_INPUT = Path("/kaggle/input/competitions/name-that-llm")

# Places searched (in order) for train.csv / test.csv. See src.data.find_data_dir.
DATA_CANDIDATES = [
    KAGGLE_INPUT,
    Path("/kaggle/input/name-that-llm"),
    DATA_RAW,
]

SEED = 42
N_FOLDS = 5

LABELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]  # Verified against train.csv["model"].unique() (2026-12-09).
LABEL2ID = {m: i for i, m in enumerate(LABELS)}
N_CLASSES = len(LABELS)


def org_of(label: str) -> str:
    """Map a model name to its organisation (gpt/gemini/claude/qwen/glm/kimi)."""
    head = label.split("-")[0]
    return "qwen" if head.startswith("qwen") else head
