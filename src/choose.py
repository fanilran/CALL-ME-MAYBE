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
    functions_names = [f.name for f in functions]
    prompt = build_prompt(functions, user_prompt)
    ids = model.encode(prompt)[0].tolist()
    generate = ""

    while generate not in functions_names:
        logits = np.array(model.get_logits_from_input_ids(ids))
        mask = np.full(len(logits), -np.inf)

        for tok_id in table:
            token = table[tok_id]
            if not token:
                continue
            new_text = generate + token
            for name in functions_names:
                is_valid = name.startswith(new_text)
                if is_valid:
                    mask[tok_id] = 0.0
                    break
        best = int(np.argmax(logits + mask))
        ids.append(best)
        generate += table[best]

    return generate
