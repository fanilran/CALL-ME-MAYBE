from .model import FunctionDef


def build_function_prompt(
        functions: list[FunctionDef],
        user_prompt: str
) -> str:
    prompt = [
        "You select the right function for a user request.",
        "Available functions:"
    ]
    for f in functions:
        prompt.append(
            f" - Name: {f.name}, description: {f.description}"
        )
    prompt.extend(
        ["", f'User request: {user_prompt}']
    )
    return "\n".join(prompt)


def build_arguments_prompt(
    function: FunctionDef,
    user_prompt: str
) -> str:

    prompt = [
        "You extract arguments for a function.",
        "",
        f"Function: {function.name}",
        f"Description: {function.description}",
        "Required parameters:"
    ]

    for name, spec in function.parameters.items():
        prompt.append(f"- {name}: {spec.type}")

    prompt.extend([
        "",
        f"User request: {user_prompt}",
        "",
        "Return only the arguments in JSON format."
    ])

    return "\n".join(prompt)
