import numpy as np
from typing import Any
import json
from llm_sdk import Small_LLM_Model
from .model import FunctionDef
from .parse import InputError
from .prompt import build_prompt_funct, build_prompt_param


def get_allowed_tokens(
        function_names: list[str],
        table: dict[int, str],
        generated: str
) -> list[int]:
    allowed = []

    for token_id, token in table.items():
        if token == "":
            continue

        candidate = generated + token

        for name in function_names:
            if name.startswith(candidate):
                allowed.append(token_id)
                break

    return allowed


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

        allowed = get_allowed_tokens(function_names, table, generated)
        if not allowed:
            raise InputError("No tokens are allowed.")

        mask = np.full(len(logits), -np.inf)
        mask[allowed] = 0.0

        best_token = int(np.argmax(logits + mask))

        ids.append(best_token)
        generated += table[best_token]

    return generated


def generate_argument(
        model: Small_LLM_Model,
        functions: FunctionDef,
        user_prompt: str,
        table: dict[int, str]
) -> Any:
    prompt = build_prompt_param(functions, user_prompt)
    ids = model.encode(prompt)[0].tolist()
    generate_ids = []
    MAX_TOKEN = 100

    for _ in range(MAX_TOKEN):
        logits = np.array(
            model.get_logits_from_input_ids(ids + generate_ids),
            dtype=float
        )
        best = int(np.argmax(logits))
        generate_ids.append(best)
        generated_text = model.decode(generate_ids)
        expected_params = list(functions.parameters.keys())

        try:
            arguments = json.loads(generated_text)

            if isinstance(arguments, dict):
                if all(param in arguments for param in expected_params):
                    break

        except json.JSONDecodeError:
            pass

    return arguments