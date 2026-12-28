# AI/ML Journey

Python se shuru karke AI/ML aur GPT tak seekhne ka mera safar. Har folder ek topic hai.

## Folders

| Folder | Kya hai |
|---|---|
| [00-python-basics](00-python-basics) | Python basics: variables, lists/dicts, functions, classes |
| [01-pytorch-basics](01-pytorch-basics) | PyTorch basics: tensors, indexing/slicing, operations, shapes, autograd |
| [02-ai-ml-diagrams](02-ai-ml-diagrams) | Diagrams (HTML): GPT flow, learning roadmap, projects roadmap |
| [03-to-do](03-to-do) | Python practice: chhota to-do app (abhi shuru kiya hai) |
| [MYGPT](MYGPT) | GPT ko scratch se banana, Andrej Karpathy ke "Let's build GPT: from scratch, in code, spelled out" video ko follow karke |

## MYGPT

Tiny Shakespeare dataset par character-level GPT.

**Ab tak ho gaya:**
- Tokenizer (`encode` / `decode`)
- Train / validation split
- Batching (`get_batch`)
- Bigram Language Model (PyTorch)
- Loss, training loop, text generation
- `estimate_loss` (train aur val loss)
- Self-attention (Head), multi-head attention
- Feed-forward, residual connection, LayerNorm, dropout
- Transformer block (`n_layer` blocks ek ke upar ek)

**Colab (GPU par bade settings ke saath chalane ke liye):** [MYGPT Colab notebook](https://colab.research.google.com/drive/1UFJDYla6yJ5FKYTHF6ULbRDI9xUO-GB4#scrollTo=_0dx9wtgvxUB)

Notes: [MYGPT/notes.md](MYGPT/notes.md)

## Run kaise karein

```bash
# virtual environment activate karo
source .venv/bin/activate

# PyTorch install (ek baar)
pip install torch numpy

# MYGPT chalao
cd MYGPT
python MYGPT.py
```

`MYGPT/input.txt` (dataset) is folder mein pehle se hai. Wapas download karni ho toh:

```bash
curl -o MYGPT/input.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
```
