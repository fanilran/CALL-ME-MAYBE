import json
from llm_sdk import Small_LLM_Model

model = Small_LLM_Model()

# 1. Le vocabulaire
path = model.get_path_to_vocab_file()
print("vocab path:", path)
with open(path) as f:
    vocab = json.load(f)
print("type:", type(vocab), "taille:", len(vocab))
print("exemples:", list(vocab.items())[:5])
print("id_max: ", max(vocab.values()))