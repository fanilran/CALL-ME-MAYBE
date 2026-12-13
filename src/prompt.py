from llm_sdk import Small_LLM_Model
from .model import FunctionDef

def build_prompt(
        functions: list[FunctionDef],
        user_prompt: str
    ) -> str:
    