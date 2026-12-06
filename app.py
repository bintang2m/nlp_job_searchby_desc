from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from nlp_engine import IndonesianJobRecommender

ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "tfidf_recommender.joblib"

app = Flask(__name__, template_folder="templates", static_folder="static")


@lru_cache(maxsize=1)
def get_engine() -> IndonesianJobRecommender:
    return IndonesianJobRecommender(MODEL_PATH)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    payload = request.get_json(silent=True) or {}
    query = str(payload.get("query", "")).strip()
    out = get_engine().recommend_by_query(query=query, top_k=6)
    return jsonify({"results": out["results"]})


if __name__ == "__main__":
    get_engine()
    app.run(host="127.0.0.1", port=5000, debug=False)
