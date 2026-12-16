"""Command-line entry point: run the function-calling pipeline."""
import sys
import json
import argparse
from pathlib import Path
from llm_sdk import Small_LLM_Model
from .token import token_id_to_text
from .pipeline import choose_function, generate_argument
from .parse import parse_functions, parse_prompts, InputError
from .prompt import build_prompt_param
from .model import FunctionCall


def main() -> int:
    """Read the inputs, call the model and write the results as JSON.

    Return 0 on success and 1 when an input or output error occurs.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--functions_definition", type=Path,
                        default=Path("data/input/functions_definition.json"))
    parser.add_argument("--input", type=Path,
                        default=Path("data/input/function_calling_tests.json"))
    parser.add_argument("--output", type=Path,
                        default=Path("data/output/function_result_tests.json"))
    args = parser.parse_args()

    try:
        functions = parse_functions(args.functions_definition)
        user_prompts = parse_prompts(args.input)
        model = Small_LLM_Model()
        vocab_path = model.get_path_to_vocab_file()
        table = token_id_to_text(vocab_path)

        res = []
        for p in user_prompts:
            function_name = choose_function(model, functions, p.prompt, table)
            fn = next(fn for fn in functions if fn.name == function_name)
            param_prompt = build_prompt_param(fn, p.prompt)
            params = generate_argument(
                model, fn, param_prompt, table, p.prompt)
            print(function_name)
            res.append(FunctionCall(
                prompt=p.prompt,
                name=function_name,
                parameters=params
            ).model_dump())

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as out:
            json.dump(res, out, indent=4, ensure_ascii=False)

    except InputError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    except OSError as e:
        print(f"Error: cannot write output: {e.strerror}", file=sys.stderr)
        return 1

    return 0


# test moulinette:
#   uv run python -m moulinette grade_student_answers --set private \
#       ../data/output/function_result_tests.json/
# take data:
#   uv run python -m moulinette prepare_exercises --set private


if __name__ == "__main__":
    sys.exit(main())
