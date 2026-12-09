"""Entry point: uv run python -m src."""

import argparse
import sys
from pathlib import Path

from .parse import InputError, pars_function, pars_prompt


def parse_args() -> argparse.Namespace:
    """Parse the command line arguments.

    Returns:
        The parsed arguments with default paths from the subject.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=Path("data/input/functions_definition.json"),
        help="path of the functions definition file",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/input/function_calling_tests.json"),
        help="path of the prompts file",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/output/function_calling_results.json"),
        help="path of the output file",
    )
    return parser.parse_args()


def main() -> int:
    """Run the program.

    Returns:
        0 on success, 1 if an input file is invalid.
    """
    args = parse_args()
    try:
        functions = pars_function(args.functions_definition)
        prompts = pars_prompt(args.input)
    except InputError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    print(" Functions:")
    for i in functions:
        print(f"{i} functions")
    print("\n Prompts:")
    for i in prompts:
        print(f"{i} prompts loaded")
    # Next step: constrained decoding for each prompt.
    return 0


if __name__ == "__main__":
    sys.exit(main())