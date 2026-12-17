"""Constrained decoding of booleans, arrays and objects."""
import json
import re
import numpy as np
from typing import Any
from .model import TypeSpec
from .parse import InputError

JSON_TYPES = {"boolean", "bool", "array", "object"}
NUMBER_CHARS = re.compile(r"[-0-9.eE+]*")
INTEGER = re.compile(r"-?(0|[1-9]\d*)")
NUMBER = re.compile(r"-?(0|[1-9]\d*)(\.\d+)?")
MAX_DEPTH = 5
MAX_JSON_TOKENS = 200


class _Incomplete(Exception):
    """The text is a valid beginning but the value is not finished."""


class _Invalid(Exception):
    """The text cannot become a valid value."""


def _literal(text: str, pos: int, word: str) -> int:
    """Read word at pos and return the position after it."""
    part = text[pos:pos + len(word)]
    if part == word:
        return pos + len(word)
    if word.startswith(part):
        raise _Incomplete
    raise _Invalid


def _space(text: str, pos: int) -> int:
    """Skip at most one space, so the model cannot loop on spaces."""
    return pos + 1 if text[pos:pos + 1] == " " else pos


def _peek(text: str, pos: int) -> str:
    """Return the character at pos, if the text goes that far."""
    if pos >= len(text):
        raise _Incomplete
    return text[pos]


def _string(text: str, pos: int) -> int:
    """Read a JSON string (without escapes) and return its end."""
    pos = _literal(text, pos, '"')
    while _peek(text, pos) != '"':
        if text[pos] == "\\" or text[pos] < " ":
            raise _Invalid
        pos += 1
    return pos + 1


def _number(text: str, pos: int, integer: bool) -> int:
    """Read a number. It ends at the first non numeric character."""
    match = NUMBER_CHARS.match(text, pos)
    end = match.end() if match else pos
    word = text[pos:end]
    full = INTEGER if integer else NUMBER
    if end == len(text):
        # Unfinished: check that one more digit could make it valid.
        if (word in ("", "-") or full.fullmatch(word)
                or full.fullmatch(word + "0")):
            raise _Incomplete
        raise _Invalid
    if not full.fullmatch(word):
        raise _Invalid
    return end


def _array(text: str, pos: int, items: TypeSpec | None, depth: int) -> int:
    """Read an array whose elements follow items."""
    pos = _literal(text, pos, "[")
    if _peek(text, pos) == "]":
        return pos + 1
    while True:
        pos = _value(text, pos, items, depth + 1)
        if _peek(text, pos) == "]":
            return pos + 1
        pos = _space(text, _literal(text, pos, ","))


def _object(text: str, pos: int, spec: TypeSpec | None, depth: int) -> int:
    """Read an object, with the declared properties when there are any."""
    pos = _literal(text, pos, "{")
    properties = spec.properties if spec else None
    if properties:
        for i, (key, sub) in enumerate(properties.items()):
            if i:
                pos = _space(text, _literal(text, pos, ","))
            pos = _literal(text, pos, json.dumps(key))
            pos = _space(text, _literal(text, pos, ":"))
            pos = _value(text, pos, sub, depth + 1)
        return _literal(text, pos, "}")
    if _peek(text, pos) == "}":
        return pos + 1
    while True:
        pos = _string(text, pos)
        pos = _space(text, _literal(text, pos, ":"))
        pos = _value(text, pos, None, depth + 1)
        if _peek(text, pos) == "}":
            return pos + 1
        pos = _space(text, _literal(text, pos, ","))


def _value(text: str, pos: int, spec: TypeSpec | None, depth: int) -> int:
    """Read a value of the type given by spec (None means any type)."""
    if depth > MAX_DEPTH:
        raise _Invalid
    first = _peek(text, pos)
    kind = spec.type if spec else {
        '"': "string", "[": "array", "{": "object",
        "t": "boolean", "f": "boolean",
    }.get(first, "number")
    if kind in ("boolean", "bool"):
        return _literal(text, pos, "true" if first == "t" else "false")
    if kind in ("string", "str"):
        return _string(text, pos)
    if kind in ("integer", "int"):
        return _number(text, pos, True)
    if kind in ("number", "float"):
        return _number(text, pos, False)
    if kind == "array":
        return _array(text, pos, spec.items if spec else None, depth)
    if kind == "object":
        return _object(text, pos, spec, depth)
    raise InputError(f"Unsupported type: {kind}")


def complete_length(text: str, spec: TypeSpec) -> int | None:
    """Return the length of the complete value starting text.

    Return None if text is only a valid beginning. Raise ValueError if it
    cannot become a value of this type.
    """
    try:
        return _value(text, 0, spec, 0)
    except _Incomplete:
        return None
    except _Invalid:
        raise ValueError(text) from None


def generate_json(
        model: Any,
        ids: list[int],
        table: dict[int, str],
        spec: TypeSpec
) -> str:
    """Generate the JSON text of a value. Does not modify ids.

    At each step, take the most likely token that keeps the text valid.
    """
    gen: list[int] = []
    text = ""
    for _ in range(MAX_JSON_TOKENS):
        logits = np.array(
            model.get_logits_from_input_ids(ids + gen), dtype=float)
        for best in np.argsort(-logits, kind="stable"):
            piece = table.get(int(best))
            if not piece:
                continue
            try:
                end = complete_length(text + piece, spec)
            except ValueError:
                continue
            break
        else:
            raise InputError("No tokens are allowed.")
        text += piece
        if end is not None:
            return text[:end]
        gen.append(int(best))
    raise InputError(f"Value too long for type {spec.type}: {text!r}")
