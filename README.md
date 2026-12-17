*This project has been created as part of the 42 curriculum by fanilran.*

# call me maybe

## Description

This project translates natural-language requests into structured function calls, using the small model **Qwen/Qwen3-0.6B**. The program does not answer the request: it chooses which function to call and extracts its arguments.

```
"What is the sum of 2 and 3?"  ->  fn_add_numbers {"a": 2.0, "b": 3.0}
```

A small model is unreliable at writing JSON on its own, so the program uses **constrained decoding**: at each step, the tokens that would break the expected format are forbidden before the next token is picked.

## Instructions

### Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/)
- The `llm_sdk/` package at the root of the repository
- An internet connection on the first run, to download the model

### Setup on 42 computers (disk quota)

Dependencies and model weights can exceed the home directory quota. Before installing, add these lines to your `~/.zshrc` to store them in `goinfre`:

```bash
export UV_CACHE_DIR="$HOME/goinfre/uv_cache"
export UV_PROJECT_ENVIRONMENT="$HOME/goinfre/call-me-maybe-venv"
export HF_HOME="$HOME/goinfre/huggingface"
export UV_LINK_MODE=copy
```

Then reload the shell:

```bash
source ~/.zshrc
```

- `UV_CACHE_DIR`: uv download cache.
- `UV_PROJECT_ENVIRONMENT`: location of the virtual environment (instead of `.venv`). It applies to every uv project opened from this shell.
- `HF_HOME`: Hugging Face cache, including the model weights.
- `UV_LINK_MODE=copy`: copies files instead of linking them, which avoids link warnings.

`goinfre` is local to each machine and may be wiped. On another computer, install the dependencies again.

### Installation

```bash
make install
```

### Execution

```bash
make run
```

| Option | Default |
|---|---|
| `--functions_definition` | `data/input/functions_definition.json` |
| `--input` | `data/input/function_calling_tests.json` |
| `--output` | `data/output/function_calling_results.json` |

### Other rules

```bash
make lint
make lint-strict
make clean
```

## Example usage

```bash
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calling_results.json
```

Input (`function_calling_tests.json`):

```json
[
  {"prompt": "Reverse the string 'hello'"}
]
```

Expected output:

```json
[
    {
        "prompt": "Reverse the string 'hello'",
        "name": "fn_reverse_string",
        "parameters": {
            "s": "hello"
        }
    }
]
```

## Algorithm explanation

For each request, the program runs two constrained generations. In both, the model returns one logit per token, the logits of forbidden tokens are set to `-inf`, and the highest remaining one is taken (greedy decoding).

The token texts come from the vocabulary file (`get_path_to_vocab_file`). `token.py` maps each token id to its text, turns the markers `Ġ` and `Ċ` into a space and a newline, and keeps ASCII tokens only.

### Step 1: choosing the function

The prompt lists every function name and description, followed by the request. A token is allowed only if the text generated so far, plus this token, is still a prefix of at least one function name. Generation stops as soon as a single name matches, which saves model calls. The result is therefore always an existing function, and the choice is made by the model.

### Step 2: generating the arguments

The program writes the JSON skeleton itself (`{`, parameter names, quotes, commas, `}`). The model only generates the values, one parameter at a time, according to the declared type.

| Type | Constraint | End of value |
|---|---|---|
| `int`, `integer` | Digits and `-`; the text must stay a valid integer prefix | `,` or `}` once the number is complete |
| `number`, `float` | Digits, `-` and `.`; same rule for decimals | `,` or `}` once the number is complete |
| `string`, `str` | No newline or backslash | A closing quote, or 60 tokens |
| `boolean`, `bool` | The text must stay a prefix of `true` or `false` | The word is complete |
| `array` | The text must stay a valid JSON array; elements follow `items` when declared | The closing `]` |
| `object` | The text must stay a valid JSON object; keys follow `properties` when declared | The closing `}` |

For booleans, arrays and objects (`json_decode.py`), the most likely token that keeps the value valid is taken at each step, with at most 200 tokens and 5 nesting levels.

Numbers found in the request guide numeric values. When the request contains exactly as many numbers as the function has numeric parameters, they are matched in order.

### Corrections after generation

The small model makes recurring mistakes, so a few targeted fixes are applied to the values (never to the choice of the function):

- **Reversed values:** if a string is absent from the request but its reverse is present, it is reversed back.
- **Lost minus sign:** if the model writes `2` and the request says `-2`, the sign is restored.
- **Unknown number:** a number absent from the request is generated again, restricted to the numbers of the request.
- **Useless regex:** a `regex` or `pattern` value that matches nothing in the source is retried, forced to start with `[`.
- **Symbol names:** for replacement functions, words such as "asterisks" or "dashes" become `*` or `-`.

## Design decisions

- **JSON structure written by the code.** Keys and punctuation are never left to the model, so the structure cannot be wrong and fewer tokens are generated.
- **Two separate prompts.** Function choice and argument extraction are different tasks, each with a shorter and clearer prompt.
- **Few-shot examples selected by signature.** The argument prompt uses examples with the same parameter types as the chosen function, with two generic examples as a fallback.
- **Pydantic models** (`model.py`) validate function definitions, prompts and results.
- **Cached token lists.** The filtered vocabulary subsets are computed once and reused.

### Project layout

| File | Role |
|---|---|
| `src/__main__.py` | Command line, main loop, output writing |
| `src/parse.py` | Reading and validating the input files |
| `src/model.py` | Pydantic models |
| `src/prompt.py` | Prompt construction |
| `src/token.py` | Token id to text table |
| `src/pipeline.py` | Constrained decoding and corrections |
| `src/json_decode.py` | Constrained decoding of booleans, arrays and objects |

## Performance analysis

- **Reliability:** the JSON file is built from Python objects with `json.dump`, and each value is constrained by its declared type.
- **Accuracy:** not guaranteed by the constraints. A value can have the right type and still be wrong. The target of the subject is 90% or more.
- **Speed:** one model call per generated token. The target of the subject is under 5 minutes for the whole test set.

### Limitations

- The corrections listed above are not applied to values inside arrays and objects.
- Generated strings are limited to ASCII, without backslashes or double quotes, so regexes such as `\d` cannot be produced.
- An error while generating one call stops the run, and no output file is written.

## Challenges faced

- **Invalid function names:** solved by the prefix constraint.
- **Invented or altered numbers:** solved by restricting numbers to those of the request and restoring lost signs.
- **Reversed strings and poor regexes:** solved by the corrections described above and by few-shot examples.

## Testing strategy

Missing files, invalid JSON and wrong structures are detected in `parse.py` and reported with an error message.

Static checks are run with `make lint`.

## Resources

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [uv documentation](https://docs.astral.sh/uv/)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [NumPy documentation](https://numpy.org/doc/)
- [Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702) (Willard and Louf, 2023)
- [JSON specification](https://www.json.org/)

### Use of AI

For this project, AI assistance covered documentation (this README) and help with type-checking errors and testing.
