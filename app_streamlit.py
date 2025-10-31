from __future__ import annotations
import html
import os
from typing import List, Tuple

import numpy as np
import streamlit as st

# Reuse detector utilities from the existing module
from japanese_watermark_detector_sentence_piece import (
    load_sp,
    normalize_text,
    z_score_for_tokens,
    green_red_partition,
)


@st.cache_resource(show_spinner=False)
def get_sp(model_path: str):
    return load_sp(model_path)


def colorize_tokens_inverted(sp, token_ids: List[int], gamma: float, key: str) -> str:
    """
    Color mapping inverted for UI requirement:
    - Human-like (watermark-disfavored) => green
    - AI-like (watermark-favored) => red
    """
    vocab_size = sp.GetPieceSize()
    prev = 0
    spans: List[str] = []
    # Pre-allocate boolean mask once per step to avoid repeated set creation
    for tok in token_ids:
        piece = sp.IdToPiece(tok)
        text = html.escape(sp.DecodeIds([tok]))
        green, _ = green_red_partition(vocab_size, gamma, prev, key)
        green_mask = np.zeros(vocab_size, dtype=bool)
        green_mask[green] = True
        is_watermark_favored = bool(green_mask[tok])
        color = "#ef4444" if is_watermark_favored else "#15a34a"  # AI=red, Human=green
        spans.append(f'<span style="color:{color}">{text}</span>')
        prev = tok
    return "".join(spans)


def main():
    st.set_page_config(page_title="Japanese Watermark Detector", layout="wide")
    st.title("日本語ウォーターマーク判定（トークン可視化）")
    st.caption("緑: 人間らしい可能性が高いトークン / 赤: AI生成らしい可能性が高いトークン")

    with st.sidebar:
        st.header("設定")
        default_model = "japanese_sp.model"
        model_path = st.text_input("SentencePieceモデルパス", value=default_model)
        gamma = st.slider("gamma (green率)", min_value=0.05, max_value=0.95, value=0.5, step=0.05)
        key = st.text_input("共有シークレットキー", value="your-shared-secret-key")
        normalize = st.checkbox("NFKCで正規化", value=True)

    text = st.text_area("文章を入力", height=200, placeholder="ここに日本語テキストを貼り付けてください")

    if st.button("判定する", type="primary"):
        if not text.strip():
            st.warning("テキストを入力してください。")
            return
        if not os.path.exists(model_path):
            st.error(f"SentencePieceモデルが見つかりません: {model_path}")
            return

        try:
            sp = get_sp(model_path)
        except Exception as e:
            st.exception(e)
            return

        proc_text = normalize_text(text) if normalize else text
        token_ids = sp.EncodeAsIds(proc_text)
        vocab_size = sp.GetPieceSize()

        z, hits = z_score_for_tokens(token_ids, vocab_size, gamma, key)
        T = len(token_ids)
        phat = (hits / T) if T else 0.0

        # Metrics
        left, right = st.columns([1, 2])
        with left:
            st.metric(label="トークン数", value=T)
            st.metric(label="green一致数 (AI有利)", value=hits)
            st.metric(label="一致率", value=f"{phat:.3f}")
            st.metric(label="Zスコア", value=f"{z:.3f}")
        with right:
            # Simple one-sided interpretation matching original script thresholds
            if z >= 4.0:
                judgement = "極めてウォーターマークらしい (AI生成の可能性が高い)"
            elif z >= 3.0:
                judgement = "ウォーターマークらしい (AI生成の可能性あり)"
            else:
                judgement = "判定困難 / 非ウォーターマーク寄り"
            st.subheader("総合判定")
            st.write(judgement)

        # Token coloring (inverted mapping for UI requirement)
        html_snippet = colorize_tokens_inverted(sp, token_ids, gamma, key)
        st.markdown(
            "<div style='font-family: system-ui, sans-serif; line-height:1.9; font-size:18px'>" + html_snippet + "</div>",
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()


