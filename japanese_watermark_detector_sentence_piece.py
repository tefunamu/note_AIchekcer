"""
Japanese Watermark Detector (SentencePiece)
------------------------------------------
Implements the *detection* side of "A Watermark for Large Language Models"
for Japanese text, assuming the text was generated with the soft watermarking
scheme and a known (shared) secret key.

What this script does
- Tokenize Japanese text with SentencePiece
- Reconstruct per-position green lists using (prev_token, key, gamma)
- Count green hits and compute the one-proportion z-test
- Produce a simple HTML snippet that colorizes tokens by whether they
  align with the watermark at that position (green = watermark-favored,
  red = watermark-disfavored). **Note**: red does NOT prove human writing;
  detection is statistical, not per-token ground truth.

What this script does NOT do
- It does not embed a watermark. Embedding requires access to the LM generation
  loop to add delta to green logits at sampling time.

Requirements
- sentencepiece

Usage
- Set SPM_MODEL to your SentencePiece model file
- Run the script and pass a Japanese string

Caveats
- You must use the same tokenizer family that was used during watermark embedding.
- You must know the same `key` and `gamma` used during embedding.
- Unicode normalization should match the embedding side (we use NFKC by default).
"""
from __future__ import annotations
import hashlib
import html
import math
import sys
import unicodedata
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from sentencepiece import SentencePieceProcessor

# ---------------------------
# Config
# ---------------------------
SPM_MODEL = "japanese_sp.model"  # <- replace with your SentencePiece model path
GAMMA = 0.5                       # green list fraction used at embedding time
KEY = "your-shared-secret-key"    # shared secret (must match embedding)

# ---------------------------
# Tokenization / Normalization
# ---------------------------

def normalize_text(s: str) -> str:
    # Align normalization with embedding side; adjust if needed
    return unicodedata.normalize("NFKC", s)


def load_sp(model_path: str) -> SentencePieceProcessor:
    sp = SentencePieceProcessor()
    if not sp.Load(model_path):
        raise RuntimeError(f"Failed to load SentencePiece model: {model_path}")
    return sp

# ---------------------------
# Watermark reconstruction
# ---------------------------

def seed_from_prev_token(prev_token_id: int, key: str) -> int:
    m = hashlib.sha256()
    m.update(f"{prev_token_id}|{key}".encode("utf-8"))
    return int.from_bytes(m.digest()[:8], "big")


def green_red_partition(vocab_size: int, gamma: float, prev_token_id: int, key: str) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed_from_prev_token(prev_token_id, key))
    perm = np.arange(vocab_size)
    rng.shuffle(perm)
    k = int(round(gamma * vocab_size))
    green = perm[:k]
    red = perm[k:]
    return green, red

# ---------------------------
# Z-test computation
# ---------------------------

def z_score_for_tokens(token_ids: List[int], vocab_size: int, gamma: float, key: str) -> Tuple[float, int]:
    if not token_ids:
        return 0.0, 0
    T = len(token_ids)
    hits = 0
    prev = 0  # fixed start seed; should match embedding convention for t=0
    for tok in token_ids:
        green, _ = green_red_partition(vocab_size, gamma, prev, key)
        # boolean membership
        mask = np.zeros(vocab_size, dtype=bool)
        mask[green] = True
        hits += int(mask[tok])
        prev = tok
    # one-proportion z-test under H0: P(green)=gamma
    expected = gamma * T
    std = math.sqrt(T * gamma * (1 - gamma))
    z = (hits - expected) / std if std > 0 else float("inf")
    return z, hits

# ---------------------------
# Visualization (HTML coloring)
# ---------------------------

def colorize_tokens(sp: SentencePieceProcessor, token_ids: List[int], gamma: float, key: str) -> str:
    vocab_size = sp.GetPieceSize()
    prev = 0
    spans: List[str] = []
    for tok in token_ids:
        piece = sp.IdToPiece(tok)
        text = html.escape(sp.DecodeIds([tok]))  # decode each token for display
        green, _ = green_red_partition(vocab_size, gamma, prev, key)
        is_green = int(tok in set(green))
        color = "#15a34a" if is_green else "#ef4444"  # green / red
        spans.append(f'<span style="color:{color}">{text}</span>')
        prev = tok
    return "".join(spans)

# ---------------------------
# Main
# ---------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python detector_jp.py '日本語テキスト'\n")
        sys.exit(1)

    text = normalize_text(sys.argv[1])
    sp = load_sp(SPM_MODEL)

    token_ids = sp.EncodeAsIds(text)
    vocab_size = sp.GetPieceSize()

    z, hits = z_score_for_tokens(token_ids, vocab_size, GAMMA, KEY)
    T = len(token_ids)
    phat = hits / T if T else 0.0

    print("--- Detection Result ---")
    print(f"Tokens: {T}")
    print(f"Green hits: {hits} (rate={phat:.3f})")
    print(f"gamma: {GAMMA}")
    print(f"Z-score: {z:.3f}")
    # simple interpretation (one-sided)
    if z >= 4.0:
        print("Judgement: VERY LIKELY WATERMARKED (p≈3e-5 or less)")
    elif z >= 3.0:
        print("Judgement: LIKELY WATERMARKED")
    else:
        print("Judgement: INCONCLUSIVE / LIKELY UNWATERMARKED")

    html_snippet = colorize_tokens(sp, token_ids, GAMMA, KEY)
    with open("colored.html", "w", encoding="utf-8") as f:
        f.write("<meta charset='utf-8'>\n")
        f.write("<div style='font-family: system-ui, sans-serif; line-height:1.9; font-size:18px'>")
        f.write(html_snippet)
        f.write("</div>")
    print("\nWrote token coloring to colored.html (green=watermark-favored, red=disfavored).")

if __name__ == "__main__":
    main()
