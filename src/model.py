from typing import Any
from pydantic import BaseModel, Field


class TypeSpec(BaseModel):
    type: str


class FunctionDef(BaseModel):
    name: str = Field(min_length=1)
    description: str
    parameters: dict[str, TypeSpec]
    returns: TypeSpec


class Prompt(BaseModel):
    prompt: str = Field(min_length=1)


class FunctionCall(BaseModel):
    prompt: str
    name: str
    parameters: dict[str, Any]
