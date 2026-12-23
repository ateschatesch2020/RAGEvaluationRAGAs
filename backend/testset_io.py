"""Save and load a generated testset + cleaned document text to/from a JSON session file."""

import json
from pathlib import Path

import pandas as pd

TESTSETS_DIR = Path("testsets")


def save_session(testset_df: pd.DataFrame, cleaned_text: str, name: str) -> str:
    """Persist the testset Q&A pairs and cleaned document text to testsets/<name>.json, returning the file path."""
    TESTSETS_DIR.mkdir(exist_ok=True)
    path = TESTSETS_DIR / f"{name}.json"
    data = {
        "testset": testset_df[["user_input", "reference"]].to_dict(orient="records"),
        "cleaned_text": cleaned_text,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)


def load_session(path: str) -> tuple[pd.DataFrame, str]:
    """Load a previously saved session JSON, returning (testset_df, cleaned_text)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return pd.DataFrame(data["testset"]), data["cleaned_text"]
