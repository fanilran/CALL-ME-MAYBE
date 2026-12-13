import json
from pathlib import Path

def token_id_to_text(vocab_path: Path) -> dict[int, str]:
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    table: dict[int, str] = {}
    for tok, tid in vocab.items():
        text = tok.replace("Ġ", " ").replace("Ċ", "\n")
        if text.isascii():
            table[tid] = text
    return table


def choose_function():