from llm_sdk import Small_LLM_Model
from .model import FunctionDef


def choose_function(
        llm: Small_LLM_Model,
        functions: list[FunctionDef],
        User_prompt: str,
        table: dict[int, str]
    ):
    pass