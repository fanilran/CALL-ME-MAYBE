
from .model import FunctionDef


def build_prompt_funct(
        functions: list[FunctionDef],
        user_prompt: str
) -> str:

    prompt = [
        "Pick the one function that matches the user's intent.",
        "Answer with its exact name only.",
        "",
        "Functions:"
    ]
    for f in functions:
        prompt.extend([
            f"Name: {f.name}",
            f"Description: {f.description}",
            ""
        ])

    prompt.extend([
        f"User request: {user_prompt}",
        "",
        "Selected function:"
    ])

    return "\n".join(prompt)


def build_prompt_param(
        functions: FunctionDef,
        user_prompt: str
) -> str:
    prompt = [
        "Extract the arguments from the request as JSON.",
    ]
    prompt.extend(
        [
            f"Function: {functions.name}",
            f"Description: {functions.parameters}",
            "",
            f"Request: {user_prompt}",
            "Argument: {"
        ]
    )

    return "\n".join(prompt)