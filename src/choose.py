import json
from pathlib import Path
from parse import InputError


def token_id_to_text(vocab_path: Path):
    try:
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        
    except Exception as e:
        raise InputError(f"ERROR: {e}")
    