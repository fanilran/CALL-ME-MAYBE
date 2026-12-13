import sys
import numpy as np
import argparse
from llm_sdk import Small_LLM_Model
from .parse import InputError, parse_functions, parse_prompts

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



        
        # string = "What is the sum of two and three?"
        # tokens = model.encode(string)[0].tolist()
        # for _ in range(10):
        #     test = model.get_logits_from_input_ids(tokens)
        #     res = np.argmax(test)
        #     tokens.append(res)
        # print(f"==> {model.decode(tokens)}")

        # # for p in user_prompts:
        # #     prompt = model.encode(p.prompt)
        # #     print(prompt[0].tolist())

    except InputError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())