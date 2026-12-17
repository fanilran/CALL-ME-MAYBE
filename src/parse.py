"""Read and validate the JSON input files."""
import json
from typing import Any
from pathlib import Path
from pydantic import TypeAdapter, ValidationError
from .model import FunctionDef, Prompt


class InputError(Exception):
    """Error raised when an input file is missing or invalid."""


def first_line(error: ValidationError) -> str:
    """Return only the summary line of a validation error."""
    return str(error).splitlines()[0]


def read_file(path: Path) -> Any:
    """Load a JSON file and return its content.

    Raise InputError if the file is missing, unreadable or invalid JSON.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise InputError(f"File not found: {path}") from None
    except json.JSONDecodeError as e:
        raise InputError(
            f"Invalid JSON in {path}: {e.msg} (line {e.lineno})"
        ) from None
    except OSError as e:
        raise InputError(f"Cannot read {path}: {e.strerror}") from None


def parse_functions(path: Path) -> list[FunctionDef]:
    """Load and validate the function definitions of a JSON file."""
    data = read_file(path)
    try:
        return TypeAdapter(list[FunctionDef]).validate_python(data)
    except ValidationError as e:
        raise InputError(
            f"Invalid structure in {path}:\n{first_line(e)}"
        ) from None


def parse_prompts(path: Path) -> list[Prompt]:
    """Load and validate the user prompts of a JSON file."""
    data = read_file(path)
    try:
        return TypeAdapter(list[Prompt]).validate_python(data)
    except ValidationError as e:
        raise InputError(
            f"Invalid structure in {path}:\n{first_line(e)}"
        ) from None
