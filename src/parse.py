import json
from typing import Any
from pathlib import Path
from pydantic import TypeAdapter, ValidationError
from .model import FunctionDefinition, Prompt


class InputError(Exception):
    ...


def read_file(path: Path) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError as e:
        raise InputError(f"File not found: {path}") from None
    except json.JSONDecodeError as e:
        raise InputError(
            f"Invalid JSON in {path}: {e.msg} (line {e.lineno})"
        ) from None


def pars_function(path: Path) -> list[FunctionDefinition]:
    data = read_file(path)
    try:
        return TypeAdapter(list[FunctionDefinition]).validate_python(data)
    except ValidationError as e:
        raise InputError(f"Invalid structure in {path}:\n{e}") from None


def pars_prompt(path: Path) -> list[Prompt]:
    data = read_file(path)
    try:
        return TypeAdapter(list[Prompt]).validate_python(data)
    except ValidationError as e:
        raise InputError(f"Invalid structure in {path}:\n{e}") from None
