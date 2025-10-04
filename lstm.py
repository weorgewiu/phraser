import math
import random
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import nltk
from nltk.tokenize import TreebankWordTokenizer
from datasets import load_dataset

# Ensure tokenizer resources
nltk.download('punkt', quiet=True)
tok = TreebankWordTokenizer()

# ---------------------------
# 1) Data loading & tokenization
# ---------------------------
def tokenize(s: str) -> List[str]:
    s = s.strip()
    if not s:
        return []
    return tok.tokenize(s)

SPECIALS = {
    "<pad>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<unk>": 3,
}

def build_vocab(sentences: List[str], min_freq: int = 2, max_size: int = 50000):
    freq = {}
    for s in sentences:
        for w in tokenize(s):
            freq[w] = freq.get(w, 0) + 1
    # sort by freq desc, then alphabetically for determinism
    items = sorted([w for w, c in freq.items() if c >= min_freq], key=lambda w: (-freq[w], w))
    items = items[: max_size - len(SPECIALS)]
    word2id = {**SPECIALS}
    for w in items:
        word2id[w] = len(word2id)
    id2word = {i: w for w, i in word2id.items()}
    return word2id, id2word

def encode(words: List[str], word2id) -> List[int]:
    return [word2id.get(w, SPECIALS["<unk>"]) for w in words]

def prepare_sentence(sentence: str, word2id) -> List[int]:
    words = ["<bos>"] + tokenize(sentence) + ["<eos>"]
    return encode(words, word2id)

# ---------------------------
# 2) Dataset -> (input_ids, target_ids)
# ---------------------------
class LMDataset(torch.utils.data.Dataset):
    def __init__(self, sentences: List[str], word2id):
        self.seqs = [prepare_sentence(s, word2id) for s in sentences if s.strip()]
        self.pad_id = SPECIALS["<pad>"]

    def __len__(self):
        return len(self.seqs)

    def __getitem__(self, idx):
        seq = self.seqs[idx]
        x = seq[:-1]   # input
        y = seq[1:]    # target
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

def collate_pad(batch, pad_id=SPECIALS["<pad>"]):
    xs, ys = zip(*batch)
    maxlen = max(x.size(0) for x in xs)
    X = torch.full((len(xs), maxlen), pad_id, dtype=torch.long)
    Y = torch.full((len(ys), maxlen), pad_id, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        X[i, :x.size(0)] = x
        Y[i, :y.size(0)] = y
    return X, Y

# ---------------------------
# 3) Model
# ---------------------------
class LSTMLM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim=256, hidden=512, layers=2, dropout=0.2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, emb_dim, padding_idx=SPECIALS["<pad>"])
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.proj = nn.Linear(hidden, vocab_size)

    def forward(self, x, hidden=None):
        # x: (B, T)
        emb = self.embed(x)        # (B, T, E)
        out, hidden = self.lstm(emb, hidden)  # (B, T, H)
        logits = self.proj(out)    # (B, T, V)
        return logits, hidden

# ---------------------------
# 4) Training / Evaluation
# ---------------------------
def train_epoch(model, loader, opt, device):
    model.train()
    total_loss, total_tokens = 0.0, 0
    crit = nn.CrossEntropyLoss(ignore_index=SPECIALS["<pad>"])
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        opt.zero_grad()
        logits, _ = model(X)
        loss = crit(logits.view(-1, logits.size(-1)), Y.view(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tokens = (Y != SPECIALS["<pad>"]).sum().item()
        total_loss += loss.item() * tokens
        total_tokens += tokens
    return total_loss / max(total_tokens, 1)

@torch.no_grad()
def eval_perplexity(model, loader, device):
    model.eval()
    crit = nn.CrossEntropyLoss(ignore_index=SPECIALS["<pad>"], reduction='sum')
    total_loss, total_tokens = 0.0, 0
    for X, Y in loader:
        X, Y = X.to(device), Y.to(device)
        logits, _ = model(X)
        loss = crit(logits.view(-1, logits.size(-1)), Y.view(-1)).item()
        tokens = (Y != SPECIALS["<pad>"]).sum().item()
        total_loss += loss
        total_tokens += tokens
    if total_tokens == 0:
        return float("inf")
    nll = total_loss / total_tokens
    return math.exp(nll)

# ---------------------------
# 5) Generation (prompt or none)
# ---------------------------
@torch.no_grad()
def generate(
    model, word2id, id2word, prompt: str = "", max_new_tokens: int = 30,
    temperature: float = 1.0, top_k: int = 50, device="cpu"
) -> str:
    model.eval()
    # Seed with <bos> + prompt tokens
    if prompt and prompt.strip():
        seed_words = ["<bos>"] + tokenize(prompt)
    else:
        seed_words = ["<bos>"]
    x = torch.tensor([encode(seed_words, word2id)], dtype=torch.long).to(device)

    hidden = None
    # Warm up the LSTM with the seed
    logits, hidden = model(x, hidden)

    out_ids = []
    next_id = None

    for _ in range(max_new_tokens):
        last_logits = logits[0, -1] / max(temperature, 1e-6)  # (V,)
        # Top-k filtering
        if top_k is not None and top_k > 0 and top_k < last_logits.size(0):
            vals, idxs = torch.topk(last_logits, top_k)
            mask = torch.full_like(last_logits, float('-inf'))
            mask[idxs] = vals
            last_logits = mask
        probs = torch.softmax(last_logits, dim=-1)
        next_id = torch.multinomial(probs, 1).item()
        if next_id == SPECIALS["<eos>"]:
            break
        out_ids.append(next_id)
        # Feed back in
        inp = torch.tensor([[next_id]], dtype=torch.long).to(device)
        logits, hidden = model(inp, hidden)

    # Build text: prompt + generated
    gen_words = [id2word.get(i, "<unk>") for i in out_ids]
    text = (prompt + " " if prompt else "") + " ".join(gen_words)
    return text.strip()

# ---------------------------
# 6) Putting it all together
# ---------------------------
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # Load PTB
    ds = load_dataset("wikitext", "wikitext-2-raw-v1")
    train_texts = ds["train"]["text"]
    valid_texts = ds["validation"]["text"]
    test_texts  = ds["test"]["text"]

    # Build vocab on training data
    word2id, id2word = build_vocab(train_texts, min_freq=2, max_size=50000)
    vocab_size = len(word2id)
    print("Vocab size:", vocab_size)

    # Datasets & loaders
    train_ds = LMDataset(train_texts, word2id)
    valid_ds = LMDataset(valid_texts, word2id)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_pad)
    valid_loader = DataLoader(valid_ds, batch_size=32, shuffle=False, collate_fn=collate_pad)

    # Model
    model = LSTMLM(vocab_size=vocab_size, emb_dim=256, hidden=512, layers=2, dropout=0.2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    # Train a few epochs (adjust as you like)
    epochs = 20
    for ep in range(1, epochs + 1):
        train_nll = train_epoch(model, train_loader, opt, device)
        val_ppl = eval_perplexity(model, valid_loader, device)
        print(f"Epoch {ep}: train NLL/token={train_nll:.4f}, valid PPL={val_ppl:.2f}")

    # ---- Usage examples ----
    # 1) No input -> generate a sentence
    print("\n=== Generation (no prompt) ===")
    print(generate(model, word2id, id2word, prompt="", max_new_tokens=30, temperature=0.9, top_k=50, device=device))

    # 2) With a prompt -> continue it
    print("\n=== Continuation (with prompt) ===")
    print(generate(model, word2id, id2word, prompt="I am", max_new_tokens=30, temperature=0.9, top_k=50, device=device))

if __name__ == "__main__":
    main()