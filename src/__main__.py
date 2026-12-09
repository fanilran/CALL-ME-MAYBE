"""Entry point: uv run python -m src."""

import argparse
import sys
from llm_sdk import Small_LLM_Model
from .parse import InputError, pars_function, pars_prompt


def main() -> int:
    """Run the program.

    Returns:
        0 on success, 1 if an input file is invalid.
    """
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
    ids = model.encode(prompts[0].prompt)
    input_ids = ids[0].tolist()
    log = model.get_logits_from_input_ids(input_ids)
    print(len(log))
    # print("Functions:")
    # for function in functions:
    #     print(f"{function} functions")

    # print("\nPrompts:")
    # for prompt in prompts:
    #     print(f"{prompt} prompts loaded")

    return 0


if __name__ == "__main__":
    sys.exit(main())
