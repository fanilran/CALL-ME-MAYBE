import numpy as np
from llm_sdk import Small_LLM_Model
from .model import FunctionDef
from .parse import InputError
from .prompt import build_function_prompt, build_arguments_prompt


def choose_function(
        model: Small_LLM_Model,
        functions: list[FunctionDef],
        user_prompt: str,
        table: dict[int, str]
) -> str:

    function_names = [f.name for f in functions]
    prompt = build_function_prompt(functions, user_prompt)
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


import numpy as np
from llm_sdk import Small_LLM_Model
from .model import FunctionDef
from .parse import InputError
from .prompt import build_function_prompt, build_arguments_prompt


def choose_function(
        model: Small_LLM_Model,
        functions: list[FunctionDef],
        user_prompt: str,
        table: dict[int, str]
) -> str:

    function_names = [f.name for f in functions]
    prompt = build_function_prompt(functions, user_prompt)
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


def generate_argument(
        model: Small_LLM_Model,
        function: FunctionDef,
        user_prompt: str,
        table: dict[int, str]
) -> str:

    prompt = build_arguments_prompt(function, user_prompt)
    ids = model.encode(prompt)[0].tolist()

    generated = ""
    generated_ids = []

    for _ in range(64):

        logits = np.array(
            model.get_logits_from_input_ids(ids), dtype=float
        )

        mask = np.full(len(logits), -np.inf)

        for token_id, token in table.items():

            if token == "":
                continue

            candidate = generated + token

            if generated.strip() == "":
                if candidate.strip() == "{":
                    mask[token_id] = 0.0

            elif generated.strip().startswith("{"):
                mask[token_id] = 0.0

        scores = logits + mask

        if np.all(np.isneginf(scores)):
            raise InputError("No tokens are allowed.")

        best_token = int(np.argmax(scores))

        ids.append(best_token)
        generated_ids.append(best_token)
        generated += table[best_token]

        if generated.rstrip().endswith("}"):
            break

    result = model.decode(generated_ids)

    return result
