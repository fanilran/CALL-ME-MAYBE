"""Build the prompts sent to the model."""
from .model import FunctionDef, TypeSpec


def build_prompt_funct(
        functions: list[FunctionDef],
        user_prompt: str
) -> str:
    """Build the prompt asking the model to pick a function by name."""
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


REGEX_PARAMS = {"source_string": "string", "regex": "string",
                "replacement": "string"}

EXAMPLES = [
    ("fn_repeat_text",
     {"text": "string", "times": "int"},
     "Repeat the word 'hi' 3 times",
     '{"text": "hi", "times": 3}'),
    ("fn_reverse_text",
     {"text": "string"},
     "Reverse the string 'abc'",
     '{"text": "abc"}'),
    ("fn_replace_regex", REGEX_PARAMS,
     "Replace all digits in 'a1b2' with asterisks",
     '{"source_string": "a1b2", "regex": "[0-9]", "replacement": "*"}'),
    ("fn_replace_regex", REGEX_PARAMS,
     "Replace the word 'sun' with 'moon' in 'the sun is hot'",
     '{"source_string": "the sun is hot", "regex": "sun", '
     '"replacement": "moon"}'),
    ("fn_replace_regex", REGEX_PARAMS,
     "Replace all numbers in 'a 12 b 7' with NUM",
     '{"source_string": "a 12 b 7", "regex": "[0-9]+", '
     '"replacement": "NUM"}'),
    ("fn_replace_regex", REGEX_PARAMS,
     "Replace all spaces in 'a b c' with dashes",
     '{"source_string": "a b c", "regex": " ", "replacement": "-"}'),
    ("fn_replace_regex", REGEX_PARAMS,
     "Replace all vowels in 'moon' with dots",
     '{"source_string": "moon", "regex": "[aeiouAEIOU]", '
     '"replacement": "."}'),
    ("fn_add",
     {"a": "number", "b": "number"},
     "What is the sum of -4 and 9?",
     '{"a": -4, "b": 9}'),
    ("fn_set_light",
     {"enabled": "boolean"},
     "Turn the light off",
     '{"enabled": false}'),
    ("fn_sum_list",
     {"numbers": "array"},
     "Add up 4, 8 and 15",
     '{"numbers": [4, 8, 15]}'),
    ("fn_create_user",
     {"user": "object"},
     "Create a user named Bob who is 30",
     '{"user": {"name": "Bob", "age": 30}}'),
]


def _norm(type_name: str) -> str:
    """Return a canonical type name.

    'integer' becomes 'int' and 'float' becomes 'number'.
    """
    t = type_name.lower()
    return {"integer": "int", "float": "number", "bool": "boolean"}.get(t, t)


def _params_line(params: dict[str, str]) -> str:
    """Format parameters as 'name (type)' separated by commas."""
    return ", ".join(f"{n} ({t})" for n, t in params.items())


def _describe(spec: TypeSpec) -> str:
    """Describe a type, with its items or properties when declared."""
    if spec.items:
        return f"{spec.type} of {_describe(spec.items)}"
    if spec.properties:
        fields = ", ".join(f"{n}: {_describe(s)}"
                           for n, s in spec.properties.items())
        return f"{spec.type} with {fields}"
    return spec.type


def build_prompt_param(
        function: FunctionDef,
        user_prompt: str
) -> str:
    """Build the prompt asking the model to extract a function's arguments.

    Few-shot examples whose parameter types match the function are used.
    """
    real = {n: s.type for n, s in function.parameters.items()}
    real_types = [_norm(t) for t in real.values()]
    chosen = [e for e in EXAMPLES
              if [_norm(t) for t in e[1].values()] == real_types]
    if not chosen:
        extra = {"boolean", "array", "object"} & set(real_types)
        chosen = EXAMPLES[:2] + [
            e for e in EXAMPLES if extra & set(e[1].values())]
    described = {n: _describe(s) for n, s in function.parameters.items()}

    lines = [
        "Extract the arguments of a function call from the request.",
        "The function runs later: only copy its inputs, never apply it.",
        "Copy values from the request. Never compute the result.",
        "A regex matches only the characters to replace, never the whole "
        "text (no .* around it): numbers -> [0-9]+, "
        "vowels -> [aeiouAEIOU].",
        "Write symbols as symbols: stars or asterisks -> *, dashes -> -.",
        "",
    ]
    for name, params, req, out in chosen:
        lines += [
            f"Function: {name}",
            f"Parameters: {_params_line(params)}",
            f"Request: {req}",
            f"JSON: {out}",
            "",
        ]
    lines += [
        f"Function: {function.name}",
        f"Parameters: {_params_line(described)}",
        f"Request: {user_prompt}",
        "JSON:",
    ]
    return "\n".join(lines)
