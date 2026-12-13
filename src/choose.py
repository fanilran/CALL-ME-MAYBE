import numpy as np
from llm_sdk import Small_LLM_Model
from .model import FunctionDef
from .prompt import build_prompt


def choose_function(
        model: Small_LLM_Model,
        functions: list[FunctionDef],
        user_prompt: str,
        table: dict[int, str]
    ):
    name_fn = [f.name for f in functions]
    prompt = build_prompt(functions, user_prompt)
    ids = model.encode(prompt)[0].tolist()
    generate = ""

    while generate not in name_fn:
        logits = model.get_logits_from_input_ids(ids)