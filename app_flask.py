from __future__ import annotations
import os
from functools import lru_cache
from typing import Tuple

from flask import Flask, request, render_template_string

import numpy as np

from japanese_watermark_detector_sentence_piece import (
    load_sp,
    normalize_text,
    z_score_for_tokens,
    colorize_tokens,
)


app = Flask(__name__)


@lru_cache(maxsize=4)
def get_sp(model_path: str):
    return load_sp(model_path)


TEMPLATE = """
<!doctype html>
<html lang="ja">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>日本語ウォーターマーク判定</title>
  <style>
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif; margin: 24px; }
    .container { max-width: 960px; margin: 0 auto; }
    textarea { width: 100%; height: 220px; font-size: 16px; line-height: 1.6; }
    .row { display: flex; gap: 16px; }
    .col { flex: 1; }
    .metrics { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
    .metric { background: #f5f5f5; padding: 12px; border-radius: 8px; }
    .result { margin-top: 24px; font-size: 18px; line-height: 1.9; }
    label { display: block; margin: 8px 0 4px; font-weight: 600; }
    input[type="text"], input[type="number"] { width: 100%; padding: 8px; font-size: 16px; }
    .actions { margin-top: 16px; }
    button { padding: 10px 16px; font-size: 16px; }
    .caption { color: #666; margin-bottom: 12px; }
  </style>
  <script>
    function toggleNormalize(cb) { document.getElementById('normalize').value = cb.checked ? '1' : '0'; }
  </script>
</head>
<body>
  <div class="container">
    <h1>日本語ウォーターマーク判定（SentencePiece）</h1>
    <p class="caption">緑: ウォーターマークに一致（AI有利） / 赤: 不一致</p>
    <form method="post">
      <label for="text">テキスト</label>
      <textarea id="text" name="text" placeholder="ここに日本語テキストを貼り付けてください">{{ text }}</textarea>

      <div class="row">
        <div class="col">
          <label for="model_path">SentencePieceモデルパス</label>
          <input id="model_path" name="model_path" type="text" value="{{ model_path }}" />
        </div>
        <div class="col">
          <label for="gamma">gamma (0.05 - 0.95)</label>
          <input id="gamma" name="gamma" type="number" min="0.05" max="0.95" step="0.05" value="{{ gamma }}" />
        </div>
        <div class="col">
          <label for="key">共有シークレットキー</label>
          <input id="key" name="key" type="text" value="{{ key }}" />
        </div>
      </div>

      <div style="margin-top:8px;">
        <label><input type="checkbox" onchange="toggleNormalize(this)" {{ 'checked' if normalize else '' }} /> NFKCで正規化</label>
        <input type="hidden" id="normalize" name="normalize" value="{{ '1' if normalize else '0' }}" />
      </div>

      <div class="actions">
        <button type="submit">判定する</button>
      </div>
    </form>

    {% if error %}
      <p style="color:#b91c1c; margin-top:16px;">{{ error }}</p>
    {% endif %}

    {% if computed %}
      <div class="row" style="margin-top: 16px;">
        <div class="col">
          <div class="metrics">
            <div class="metric">トークン数: <strong>{{ T }}</strong></div>
            <div class="metric">green一致数: <strong>{{ hits }}</strong></div>
            <div class="metric">一致率: <strong>{{ phat }}</strong></div>
            <div class="metric">Zスコア: <strong>{{ z }}</strong></div>
          </div>
        </div>
        <div class="col">
          <h3>総合判定</h3>
          <p>{{ judgement }}</p>
        </div>
      </div>

      <div class="result">{{ html_snippet | safe }}</div>
    {% endif %}
  </div>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    default_model = "japanese_sp.model"
    state = {
        "text": "",
        "model_path": default_model,
        "gamma": 0.5,
        "key": "your-shared-secret-key",
        "normalize": True,
        "computed": False,
        "error": "",
    }

    if request.method == "POST":
        state["text"] = (request.form.get("text") or "").strip()
        state["model_path"] = (request.form.get("model_path") or default_model).strip()
        try:
            state["gamma"] = float(request.form.get("gamma") or 0.5)
        except ValueError:
            state["gamma"] = 0.5
        state["key"] = request.form.get("key") or "your-shared-secret-key"
        state["normalize"] = (request.form.get("normalize") == "1")

        if not state["text"]:
            state["error"] = "テキストを入力してください。"
        elif not os.path.exists(state["model_path"]):
            state["error"] = f"SentencePieceモデルが見つかりません: {state['model_path']}"
        else:
            try:
                sp = get_sp(state["model_path"])  # cached
            except Exception as e:
                state["error"] = str(e)
            else:
                proc_text = normalize_text(state["text"]) if state["normalize"] else state["text"]
                token_ids = sp.EncodeAsIds(proc_text)
                vocab_size = sp.GetPieceSize()

                z, hits = z_score_for_tokens(token_ids, vocab_size, state["gamma"], state["key"])  # type: ignore[arg-type]
                T = len(token_ids)
                phat = (hits / T) if T else 0.0

                if z >= 4.0:
                    judgement = "極めてウォーターマークらしい (AI生成の可能性が高い)"
                elif z >= 3.0:
                    judgement = "ウォーターマークらしい (AI生成の可能性あり)"
                else:
                    judgement = "判定困難 / 非ウォーターマーク寄り"

                html_snippet = colorize_tokens(sp, token_ids, state["gamma"], state["key"])  # type: ignore[arg-type]

                state.update({
                    "computed": True,
                    "T": T,
                    "hits": hits,
                    "phat": f"{phat:.3f}",
                    "z": f"{z:.3f}",
                    "judgement": judgement,
                    "html_snippet": html_snippet,
                })

    return render_template_string(TEMPLATE, **state)


if __name__ == "__main__":
    app.run(debug=True)