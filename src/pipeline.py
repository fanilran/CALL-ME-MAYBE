import numpy as np
from llm_sdk import Small_LLM_Model
from .model import FunctionDef
from .parse import InputError
from .prompt import build_prompt_funct


def choose_function(
        model: Small_LLM_Model,
        functions: list[FunctionDef],
        user_prompt: str,
        table: dict[int, str]
) -> str:

    function_names = [f.name for f in functions]
    prompt = build_prompt_funct(functions, user_prompt)
    ids = model.encode(prompt)[0].tolist()
    generated = ""

    while generated not in function_names:

        logits = np.array(
            model.get_logits_from_input_ids(ids), dtype=float
        )

        mask = np.full(len(logits), -np.inf)

        for token_id, token in table.items():
            if token == "":
                continue

            candidate = generated + token

            for name in function_names:
                if name.startswith(candidate):
                    mask[token_id] = 0.0
                    break

        scores = logits + mask
        if np.all(np.isneginf(scores)):
            raise InputError("No tokens are allowed.")
        best_token = int(np.argmax(scores))

        ids.append(best_token)
        generated += table[best_token]

    return generated
