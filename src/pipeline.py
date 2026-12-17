"""Constrained decoding: choose a function and generate its arguments."""
import re
import json
import numpy as np
from typing import Any
from llm_sdk import Small_LLM_Model
from .model import FunctionDef
from .parse import InputError
from numpy.typing import NDArray
from .prompt import build_prompt_funct
from .json_decode import JSON_TYPES, generate_json

INT_TYPES = {"int", "integer"}
NUMBER_TYPES = {"number", "float"}
STRING_TYPES = {"string", "str"}
INT_PARTIAL = re.compile(r"-?\d*")
INT_FULL = re.compile(r"-?\d+")
NUM_PARTIAL = re.compile(r"-?\d*\.?\d*")
NUM_FULL = re.compile(r"-?\d+(\.\d+)?")
MAX_STRING_TOKENS = 60
NUMBER_LITERAL = re.compile(r"-?\d+(?:\.\d+)?")
SYMBOLS = {
    "asterisk": "*", "asterisks": "*", "star": "*", "stars": "*",
    "dash": "-", "dashes": "-", "hyphen": "-", "hyphens": "-",
    "underscore": "_", "underscores": "_",
}
_NON_EMPTY: dict[int, list[tuple[int, str]]] = {}
_DIGITS: dict[int, list[tuple[int, str]]] = {}
_STOP: dict[tuple[str, int], list[int]] = {}
_STRING: dict[int, tuple[NDArray[np.int_], NDArray[np.int_]]] = {}


def _non_empty(table: dict[int, str]) -> list[tuple[int, str]]:
    """Return the cached (id, text) pairs of the non-empty tokens."""
    key = id(table)
    if key not in _NON_EMPTY:
        _NON_EMPTY[key] = [(i, t) for i, t in table.items() if t]
    return _NON_EMPTY[key]


def _digit_tokens(table: dict[int, str]) -> list[tuple[int, str]]:
    """Return the cached tokens made of digits, dots and dashes only."""
    key = id(table)
    if key not in _DIGITS:
        _DIGITS[key] = [(i, t) for i, t in _non_empty(table)
                        if re.fullmatch(r"[0-9.\-]+", t)]
    return _DIGITS[key]


def _stop_ids(table: dict[int, str], stop_text: str) -> list[int]:
    """Return the cached ids of the tokens starting with stop_text."""
    key = (stop_text, id(table))
    if key not in _STOP:
        _STOP[key] = [i for i, t in _non_empty(table) if t[0] == stop_text]
    return _STOP[key]


def _string_tokens(
    table: dict[int, str],
) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
    """Tokens allowed in a JSON string, and tokens forbidden as first one."""
    key = id(table)
    if key not in _STRING:
        ok = [i for i, t in _non_empty(table)
              if "\n" not in t and "\\" not in t]
        bad = [i for i in ok
               if table[i].startswith(('"', ","))
               or (table[i].startswith(" ") and len(table[i]) > 1)]
        _STRING[key] = (np.array(ok), np.array(bad, dtype=int))
    return _STRING[key]


def get_allowed_tokens(
        function_names: list[str],
        table: dict[int, str],
        generated: str
) -> list[int]:
    """Return the ids of tokens keeping generated a prefix of a name."""
    allowed = []
    for token_id, token in _non_empty(table):
        candidate = generated + token
        for name in function_names:
            if name.startswith(candidate):
                allowed.append(token_id)
                break
    return allowed


def choose_function(
        model: Small_LLM_Model,
        functions: list[FunctionDef],
        user_prompt: str,
        table: dict[int, str]
) -> str:
    """Pick a function name token by token, constrained to valid names.

    Only tokens that keep the output a prefix of a function name are allowed.
    """
    function_names = [f.name for f in functions]
    prompt = build_prompt_funct(functions, user_prompt)
    ids = model.encode(prompt)[0].tolist()
    generated = ""

    while generated not in function_names:
        matches = [n for n in function_names if n.startswith(generated)]
        if len(matches) == 1:
            return matches[0]

        logits = np.array(
            model.get_logits_from_input_ids(ids), dtype=float
        )

        allowed = get_allowed_tokens(function_names, table, generated)
        if not allowed:
            raise InputError("No tokens are allowed.")

        mask = np.full(len(logits), -np.inf)
        mask[allowed] = 0.0

        best_token = int(np.argmax(logits + mask))

        ids.append(best_token)
        generated += table[best_token]

    return generated


def is_int(param_type: str) -> bool:
    """Tell whether a parameter type is an integer type."""
    return param_type in INT_TYPES


def get_allowed_number_tokens(
        table: dict[int, str],
        param_type: str,
        generated: str,
        stop_ids: list[int]
) -> list[int]:
    """Return the ids of tokens that can extend the number in progress.

    Stop tokens are allowed once the number written so far is complete.
    """
    partial = INT_PARTIAL if is_int(param_type) else NUM_PARTIAL
    full = INT_FULL if is_int(param_type) else NUM_FULL
    allowed = [i for i, t in _digit_tokens(table)
               if partial.fullmatch(generated + t)]
    if full.fullmatch(generated):
        allowed.extend(stop_ids)
    return allowed


def generate_number(
        model: Any,
        ids: list[int],
        table: dict[int, str],
        param_type: str,
        stop_text: str,
        choices: list[str] | None = None
) -> int | float:
    """Generate a number. Appends its tokens to ids.

    With choices, only a number written in that list can be produced.
    """
    stop_ids = _stop_ids(table, stop_text)
    stop_set = set(stop_ids)
    generated = ""
    for _ in range(20):
        logits = np.array(model.get_logits_from_input_ids(ids), dtype=float)
        allowed = get_allowed_number_tokens(
            table, param_type, generated, stop_ids)
        if choices:
            narrowed = []
            for i in allowed:
                if i in stop_set:
                    if generated in choices:
                        narrowed.append(i)
                elif any(c.startswith(generated + table[i])
                         for c in choices):
                    narrowed.append(i)
            allowed = narrowed or allowed
        if not allowed:
            raise InputError("No tokens are allowed.")
        mask = np.full(len(logits), -np.inf)
        mask[allowed] = 0.0
        best = int(np.argmax(logits + mask))
        if best in stop_set:
            break
        ids.append(best)
        generated += table[best]

    full = INT_FULL if is_int(param_type) else NUM_FULL
    if not full.fullmatch(generated):
        raise InputError(f"Invalid {param_type}: {generated!r}")
    if is_int(param_type):
        return int(generated)
    return float(generated)


def generate_string(
        model: Any,
        ids: list[int],
        table: dict[int, str],
        max_tokens: int = MAX_STRING_TOKENS
) -> str:
    """Generate the content of a JSON string. Does not modify ids."""
    ok, bad = _string_tokens(table)
    gen: list[int] = []
    generated = ""
    for _ in range(max_tokens):
        logits = np.array(
            model.get_logits_from_input_ids(ids + gen), dtype=float)
        mask = np.full(len(logits), -np.inf)
        mask[ok] = 0.0
        if not generated:
            mask[bad] = -np.inf
        best = int(np.argmax(logits + mask))
        piece = table[best]
        if '"' in piece:
            return generated + piece.split('"')[0]
        gen.append(best)
        generated += piece
    return generated


def fix_reversed(value: str, request: str) -> str:
    """Put back a copied value that the small model reversed."""
    if len(value) > 1 and value not in request and value[::-1] in request:
        return value[::-1]
    return value


def fix_symbol(name: str, value: str) -> str:
    """'asterisks' as a replacement means the symbol '*'."""
    if "replace" in name.lower():
        return SYMBOLS.get(value.strip().lower(), value)
    return value


def fix_sign(value: int | float, literals: list[str]) -> str | None:
    """Return the negative number of the request that lost its '-'.

    The small model often writes 2 for -2. If a negative number of the
    request is exactly -value, return it as written, else None.
    """
    if value <= 0:
        return None
    for lit in literals:
        if lit.startswith("-") and float(lit) == -float(value):
            return lit
    return None


def regex_ok(pattern: str, source: str) -> bool:
    """Tell whether the regex is valid and matches somewhere in source."""
    try:
        return re.search(pattern, source) is not None
    except re.error:
        return False


def fix_regex(
        model: Any,
        ids: list[int],
        table: dict[int, str],
        pattern: str,
        source: str
) -> str:
    """Retry a regex that matches nothing, forcing it to start with '['."""
    if regex_ok(pattern, source):
        return pattern
    start = ids + model.encode("[")[0].tolist()
    retry = "[" + generate_string(model, start, table)
    return retry if regex_ok(retry, source) else pattern


def generate_argument(
        model: Any,
        function: Any,
        prompt: str,
        table: dict[int, str],
        request: str
) -> dict[str, Any]:
    """Generate the arguments of the function call.

    Each parameter is produced under constraint according to its type,
    then fixed up (reversed values, symbols, useless regex).
    """
    ids = model.encode(prompt + " {")[0].tolist()
    result: dict[str, Any] = {}
    names = list(function.parameters)
    literals = NUMBER_LITERAL.findall(request)
    numeric = [n for n in names
               if function.parameters[n].type in INT_TYPES | NUMBER_TYPES]
    for i, name in enumerate(names):
        param_type = function.parameters[name].type
        is_last = i == len(names) - 1
        is_string = param_type in STRING_TYPES
        start = f'"{name}": ' + ('"' if is_string else "")
        ids += model.encode(start)[0].tolist()
        if is_string:
            raw = fix_reversed(generate_string(model, ids, table), request)
            if "regex" in name.lower() or "pattern" in name.lower():
                source = next((v for v in result.values()
                               if isinstance(v, str)), None)
                if source is not None:
                    raw = fix_regex(model, ids, table, raw, source)
            raw = fix_symbol(name, raw)
            result[name] = raw
            if raw:
                ids += model.encode(raw)[0].tolist()
            end = '"'
        elif param_type in INT_TYPES | NUMBER_TYPES:
            stop = "}" if is_last else ","
            base = list(ids)
            expected = (literals[numeric.index(name)]
                        if len(literals) == len(numeric) else None)
            value = generate_number(
                model, ids, table, param_type, stop,
                [expected] if expected else None)
            if literals and float(value) not in {float(x) for x in literals}:
                signed = fix_sign(value, literals)
                ids[:] = base
                if signed is not None:
                    ids += model.encode(signed)[0].tolist()
                    value = (int(float(signed)) if param_type in INT_TYPES
                             else float(signed))
                else:
                    value = generate_number(
                        model, ids, table, param_type, stop, literals)
            result[name] = value
            end = ""
        elif param_type in JSON_TYPES:
            text = generate_json(model, ids, table, function.parameters[name])
            result[name] = json.loads(text)
            ids += model.encode(text)[0].tolist()
            end = ""
        else:
            raise InputError(f"Unsupported type: {param_type}")
        ids += model.encode(end + ("}" if is_last else ", "))[0].tolist()
    return result
