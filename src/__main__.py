"""Command-line entry point: run the function-calling pipeline."""
import sys
import json
import time
import shutil
import argparse
from pathlib import Path
from typing import TextIO
from .banner import animated_banner


BANNER = r"""
  ____    _    _     _       __  __ _____   __  __    _ __   ______  _____
 / ___|  / \  | |   | |     |  \/  | ____| |  \/  |  / \\ \ / / __ )| ____|
| |     / _ \ | |   | |     | |\/| |  _|   | |\/| | / _ \\ V /|  _ \|  _|
| |___ / ___ \| |___| |___  | |  | | |___  | |  | |/ ___ \| | | |_) | |___
 \____/_/   \_\_____|_____| |_|  |_|_____| |_|  |_/_/   \_\_| |____/|_____|
"""


def color(text: str, code: str, stream: TextIO | None = None) -> str:
    """Wrap text in an ANSI color, only when the stream is a terminal."""
    if not (stream or sys.stdout).isatty():
        return text
    return f"\033[{code}m{text}\033[0m"


def parse_args() -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--functions_definition", type=Path,
                        default=Path("data/input/functions_definition.json"))
    parser.add_argument("--input", type=Path,
                        default=Path("data/input/function_calling_tests.json"))
    parser.add_argument(
        "--output", type=Path,
        default=Path("data/output/function_calling_results.json"))
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-0.6B")
    return parser.parse_args()


def run(args: argparse.Namespace) -> int:
    """Process every prompt. Return 1 if at least one of them failed."""
    from llm_sdk import Small_LLM_Model
    from .model import FunctionCall
    from .parse import parse_functions, parse_prompts
    from .pipeline import choose_function, generate_argument
    from .prompt import build_prompt_param
    from .token import token_id_to_text

    functions = parse_functions(args.functions_definition)
    user_prompts = parse_prompts(args.input)
    print("Loading the model...", flush=True)
    model = Small_LLM_Model(args.model_name)
    table = token_id_to_text(model.get_path_to_vocab_file())

    res = []
    status = 0
    for p in user_prompts:
        try:
            name = choose_function(model, functions, p.prompt, table)
            fn = next(f for f in functions if f.name == name)
            params = generate_argument(
                model, fn, build_prompt_param(fn, p.prompt), table, p.prompt)
            res.append(FunctionCall(
                prompt=p.prompt, name=name, parameters=params
            ).model_dump())
            print(color(name, "1;36"), color(str(params), "33"), flush=True)
        except Exception as e:
            print(color(f"Error on {p.prompt!r}: {e}", "31", sys.stderr),
                  file=sys.stderr)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as out:
        json.dump(res, out, indent=4, ensure_ascii=False)
    return status


def main() -> int:
    """Run the program and turn every failure into a clear message."""
    args = parse_args()
    try:
        with animated_banner():
            return run(args)
    except KeyboardInterrupt:
        print(color("Interrupted.", "31", sys.stderr),
              end="", file=sys.stderr, flush=True)
        return 130
    except Exception as e:
        print(color(f"Error: {e}", "31", sys.stderr), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
