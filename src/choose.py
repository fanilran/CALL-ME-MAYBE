import numpy as np
import sys
from llm_sdk import Small_LLM_Model
from .parse import FunctionDef, InputError


def build_prompt(functions: list[FunctionDef], user_prompt: str) -> str:
    lines = ["You select the right function for a user request.",
             "Available functions:"]
    for f in functions:
        lines.append(f"- {f.name}: {f.description}")
    lines.append("")
    lines.append(f"Request: {user_prompt}")
    lines.append('Answer: {"name": "')
    print("\n".join(lines))
    sys.exit(1)


def choose_function(
        llm: Small_LLM_Model,
        table: dict[int, str],
        functions: list[FunctionDef],
        user_prompt: str
    ) -> str:

    names = [f.name for f in functions]
    prompt = build_prompt(functions, user_prompt)
    ids = llm.encode(prompt)[0].tolist()
    generated = ""

    while generated not in names:
        logits = np.array(llm.get_logits_from_input_ids(ids), dtype=float)

        mask = np.full(len(logits), -np.inf)

        for token_id, text in table.items():
            if text == "":
                continue
            for name in names:
                if name.startswith(generated + text):
                    mask[token_id] = 0.0
                    break

        best = int(np.argmax(logits + mask))
        ids.append(best)
        generated += table[best]

    return generated