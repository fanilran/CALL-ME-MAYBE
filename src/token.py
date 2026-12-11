import json
from pathlib import Path


def build_id_to_text(vocab_path: str) -> dict[int, str]:
    with open(Path(vocab_path), encoding="utf-8") as f:
        vocab: dict[str, int] = json.load(f)
    table: dict[int, str] = {}
    for tok, tid in vocab.items():
        text = tok.replace("Ġ", " ").replace("Ċ", "\n")
        if text.isascii():
            table[tid] = text
    return table