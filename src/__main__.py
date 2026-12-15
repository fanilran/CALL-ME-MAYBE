import sys
import json
import argparse
from llm_sdk import Small_LLM_Model
from .token import token_id_to_text
from .pipeline import choose_function, generate_argument
from .parse import parse_functions, parse_prompts, InputError


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--functions_definition",
                        default="data/input/functions_definition.json")
    parser.add_argument("--input",
                        default="data/input/function_calling_tests.json")
    parser.add_argument("--output",
                        default="data/output/function_result_tests.json")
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
            f = next(fn for fn in functions if fn.name == function_name)
            params = generate_argument(model, f, p.prompt, table)
            print("Prompt:", p.prompt)
            print("Function:", function_name)
            print(params)
            print()
            res.append({
                "prompt": p.prompt,
                "function": function_name,
                "parameters": params
            })
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=4, ensure_ascii=False)

    except InputError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
