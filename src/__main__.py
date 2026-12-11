import sys
import argparse
from pathlib import Path
from llm_sdk import Small_LLM_Model
from .parse import InputError, parse_functions, parse_prompts
from .token import build_id_to_text
from .choose import choose_function


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--functions_definition", type=Path,
        default=Path("data/input/functions_definition.json")
    )
    parser.add_argument(
        "--input", type=Path,
        default=Path("data/input/function_calling_tests.json")
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/output/function_calling_results.json")
    )
    args = parser.parse_args()

    try:
        functions = parse_functions(args.functions_definition)
        prompts = parse_prompts(args.input)
        llm = Small_LLM_Model()
        table = build_id_to_text(llm.get_path_to_vocab_file())

        for p in prompts:
            name = choose_function(llm, table, functions, p.prompt)
            print(f"{p.prompt!r} -> {name}")

    except InputError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except RuntimeError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
