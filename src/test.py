
def build_allowed_tokens(functions, table):
    names = [f.name for f in functions]
    allowed = {}

    for name in names:
        for i in range(len(name)):
            prefix = name[:i]
            if prefix in allowed:
                continue

            ids = []
            for token_id, token in table.items():
                if token == "":
                    continue
                for n in names:
                    if n.startswith(prefix + token):
                        ids.append(token_id)
                        break
            allowed[prefix] = ids

    return allowed


