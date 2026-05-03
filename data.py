"""TinyShakespeare loader with char-level tokenizer."""
import os
import urllib.request
import numpy as np
import torch

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
RAW_PATH = os.path.join(DATA_DIR, "input.txt")
TRAIN_BIN = os.path.join(DATA_DIR, "train.bin")
VAL_BIN = os.path.join(DATA_DIR, "val.bin")
META_PATH = os.path.join(DATA_DIR, "meta.npz")


def prepare():
    os.makedirs(DATA_DIR, exist_ok=True)
    if not os.path.exists(RAW_PATH):
        print(f"Downloading TinyShakespeare to {RAW_PATH}")
        urllib.request.urlretrieve(URL, RAW_PATH)
    with open(RAW_PATH, "r") as f:
        text = f.read()
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    n = len(text)
    train_text = text[: int(n * 0.9)]
    val_text = text[int(n * 0.9) :]
    train_ids = np.array([stoi[c] for c in train_text], dtype=np.uint16)
    val_ids = np.array([stoi[c] for c in val_text], dtype=np.uint16)
    train_ids.tofile(TRAIN_BIN)
    val_ids.tofile(VAL_BIN)
    np.savez(META_PATH, chars=np.array(chars), vocab_size=vocab_size)
    print(f"vocab_size={vocab_size}  train_tokens={len(train_ids):,}  val_tokens={len(val_ids):,}")
    return vocab_size, stoi, itos


def load_meta():
    if not os.path.exists(META_PATH):
        prepare()
    m = np.load(META_PATH, allow_pickle=True)
    chars = list(m["chars"])
    vocab_size = int(m["vocab_size"])
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    return vocab_size, stoi, itos


def load_split(split):
    path = TRAIN_BIN if split == "train" else VAL_BIN
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack(
        [torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix]
    )
    return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)


if __name__ == "__main__":
    prepare()
