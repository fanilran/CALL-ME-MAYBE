"""Entry point: uv run python -m src."""

import argparse
import sys
import numpy as np
from llm_sdk import Small_LLM_Model
from .parse import InputError, pars_function, pars_prompt

MAX_TOKENS = 20


def generate(model: Small_LLM_Model, prompt: str) -> str:
    input_ids = model.encode(prompt)[0].tolist()
    nb_tokens_prompt = len(input_ids)

    for _ in range(MAX_TOKENS):
        logits = model.get_logits_from_input_ids(input_ids)
        # next_token_id = max(range(len(logits)), key=lambda i: logits[i])
        next_token_id = np.argmax(logits)
        input_ids.append(next_token_id)

    return model.decode(input_ids[nb_tokens_prompt:])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--functions_definition",
                        default="data/input/functions_definition.json")
    parser.add_argument("--input",
                        default="data/input/function_calling_tests.json")
    args = parser.parse_args()

    model = Small_LLM_Model()
    try:
        functions = pars_function(args.functions_definition)
        prompts = pars_prompt(args.input)
    except InputError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(
        f"{len(functions)} fonctions chargées, "
        f"{len(prompts)} prompts chargés\n"
    )

    # for p in prompts:
    #     result = generate(model, p.prompt)
    #     print(f"Prompt : {p.prompt} {result}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())