from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
import time
from typing import Any

import joblib
import numpy as np
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.metrics.pairwise import cosine_similarity

# Kata template iklan lowongan yang tidak mencerminkan keahlian spesifik
LOWONGAN_STOPWORDS = {
    "deskripsi",
    "pekerjaan",
    "kualifikasi",
    "persyaratan",
    "tanggung",
    "jawab",
    "lowongan",
    "perusahaan",
    "kandidat",
    "posisi",
    "benefit",
}


def _load_stopwords() -> set[str]:
    """Muat daftar stopword Indonesia dari NLTK lalu gabungkan dengan kata template lowongan."""
    try:
        from nltk.corpus import stopwords

        base = set(stopwords.words("indonesian"))
    except Exception:
        base = {
            "ada", "adalah", "akan", "atau", "bagi", "banyak", "baru", "bisa",
            "dalam", "dan", "dapat", "dari", "dengan", "di", "hanya", "harus",
            "ini", "itu", "jika", "juga", "karena", "ke", "kepada", "kita",
            "lebih", "maka", "masih", "menjadi", "namun", "oleh", "pada",
            "para", "saat", "saja", "sama", "sampai", "sangat", "saya",
            "sebagai", "sebuah", "secara", "sedang", "sehingga", "selain",
            "semua", "seperti", "serta", "setelah", "setiap", "sudah",
            "tanpa", "tapi", "telah", "tentang", "tersebut", "tetapi",
            "tidak", "untuk", "yang",
        }
    return base | LOWONGAN_STOPWORDS


STOPWORDS = _load_stopwords()
TOKEN_PATTERN = re.compile(r"[a-z]{2,}")
STEMMER = StemmerFactory().create_stemmer()
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "tfidf_recommender.joblib"


@lru_cache(maxsize=2048)
def stem_word(word: str) -> str:
    """Ubah kata berimbuhan ke kata dasar dan simpan hasilnya di cache RAM."""
    return STEMMER.stem(word)


def preprocess_query(text: str) -> str:
    """Bersihkan ketikan user: huruf kecil, ambil token huruf, buang stopword, dan stemming."""
    if not text:
        return ""

    tokens = TOKEN_PATTERN.findall(text.lower())
    hasil_stem: list[str] = []
    for token in tokens:
        if token in STOPWORDS:
            continue
        kata_dasar = stem_word(token)
        if len(kata_dasar) >= 2:
            hasil_stem.append(kata_dasar)
    return " ".join(hasil_stem)


class IndonesianJobRecommender:
    """Mesin inferensi rekomendasi lowongan kerja Indonesia dari berkas model .joblib."""

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model tidak ditemukan di '{self.model_path}'. "
                "Jalankan pemodelan_tfidf.ipynb terlebih dahulu untuk mengekspor model .joblib."
            )

        t0 = time.perf_counter()
        bundle = joblib.load(self.model_path)
        if "catalog_records" in bundle:
            self.records: list[dict[str, Any]] = list(bundle["catalog_records"])
        else:
            self.records = bundle["catalog_df"].astype(str).to_dict(orient="records")

        self.vectorizer = bundle["vectorizer"]
        self.tfidf_matrix = bundle["tfidf_matrix"]
        self.feature_names: np.ndarray = self.vectorizer.get_feature_names_out()
        self.stats: dict[str, Any] = dict(bundle["stats"])
        self.stats["build_time_sec"] = round(time.perf_counter() - t0, 3)

    def _top_contributing_terms(
        self, vec_a, vec_b, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Ambil hingga N kata kunci yang paling berkontribusi terhadap skor kecocokan."""
        kontribusi = vec_a.multiply(vec_b).toarray().flatten()
        terms: list[dict[str, Any]] = []
        for pos in np.argsort(kontribusi)[::-1][:limit]:
            nilai = float(kontribusi[pos])
            if nilai <= 0.0:
                break
            terms.append(
                {
                    "feature": str(self.feature_names[pos]),
                    "contribution": round(nilai, 4),
                }
            )
        return terms

    def _row_to_item(
        self, idx: int, score: float, shared_terms: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Ubah satu record lowongan menjadi format dictionary yang rapi untuk API JSON."""
        row = self.records[idx]
        salary = str(row["salary_range"]).strip()
        return {
            "index": int(idx),
            "title": str(row["job_title"]),
            "company": str(row["company_name"]),
            "location": str(row["location"]),
            "job_type": str(row["job_type"]),
            "experience_level": str(row["experience_level"]),
            "education_req": str(row["education_req"]),
            "salary_range": salary if salary else "Tidak dicantumkan",
            "category": str(row["category"]),
            "description": str(row["description"]),
            "score": float(score),
            "score_pct": round(float(score) * 100.0, 2),
            "shared_terms": shared_terms,
        }

    def recommend_by_query(self, query: str, top_k: int = 6) -> dict[str, Any]:
        """Proses kueri user, hitung Cosine Similarity, dan kembalikan Top-K lowongan."""
        t0 = time.perf_counter()
        cleaned_query = preprocess_query(query)
        q_vec = self.vectorizer.transform([cleaned_query])

        if not cleaned_query or q_vec.nnz == 0:
            return {
                "results": [],
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        sims = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        ranked_indices = np.argsort(sims)[::-1]

        results: list[dict[str, Any]] = []
        for idx in ranked_indices[:top_k]:
            score = float(sims[idx])
            if score <= 0.0:
                break
            shared = self._top_contributing_terms(
                q_vec, self.tfidf_matrix[int(idx)], limit=5
            )
            results.append(self._row_to_item(int(idx), score, shared))

        return {
            "results": results,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
