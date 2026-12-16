"""Build the token id to text table from the vocabulary file."""
import json
from pathlib import Path


def token_id_to_text(vocab_path: str | Path) -> dict[int, str]:
    """Map each token id to its text, keeping ASCII tokens only.

    The byte-level markers 'Ġ' and 'Ċ' become a space and a newline.
    """
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    table: dict[int, str] = {}
    for tok, tid in vocab.items():
        text = tok.replace("Ġ", " ").replace("Ċ", "\n")
        if text.isascii():
            table[tid] = text
    return table
