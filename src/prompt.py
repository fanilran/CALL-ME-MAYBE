from llm_sdk import Small_LLM_Model
from .model import FunctionDef

def build_prompt(
        functions: list[FunctionDef],
        user_prompt: str
    ) -> str:
    prompt = [
        "You select the right function for a user request.",
        "Available functions:"
    ]
    for f in functions:
        prompt.append(
            f" - Name: {f.name}, description: {f.description}"
        )
    prompt.extend(
        ["", f'User request: {user_prompt}', 'Answer: {"name": "']
    )
    return "\n".join(prompt)