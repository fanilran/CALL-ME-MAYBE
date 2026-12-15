import sys
import json
import argparse
from llm_sdk import Small_LLM_Model
from .token import token_id_to_text
from .pipeline import choose_function
from .parse import parse_functions, parse_prompts, InputError
from .prompt import build_prompt_param
from .test import build_allowed_tokens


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

        allowed = build_allowed_tokens(functions, table)
        print(allowed)

        # res = []
        # for p in user_prompts:
        #     function_name = choose_function(model, functions, p.prompt, table)
        #     for fn in functions:
        #         if fn.name == function_name:
        #             f = fn
        #             break
        #     print(build_prompt_param(f, p.prompt))
        #     res.append({
        #         "prompt": p.prompt,
        #         "function": function_name
        #     })
        # with open(args.output, "w", encoding="utf-8") as f:
        #     json.dump(res, f, indent=4, ensure_ascii=False)

    except InputError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
