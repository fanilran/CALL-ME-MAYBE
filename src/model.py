"""Pydantic models for function definitions, prompts and results."""
from typing import Any
from pydantic import BaseModel, Field


class TypeSpec(BaseModel):
    """Type of a parameter or of a return value."""

    type: str
    items: "TypeSpec | None" = None
    properties: "dict[str, TypeSpec] | None" = None


class FunctionDef(BaseModel):
    """Definition of a function: name, description, parameters, returns."""

    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, TypeSpec]
    returns: TypeSpec


class Prompt(BaseModel):
    """User request for which a function call must be produced."""

    prompt: str = Field(min_length=1)


class FunctionCall(BaseModel):
    """Function chosen for a prompt, with its generated parameters."""

    prompt: str
    name: str
    parameters: dict[str, Any]
