from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_FALLBACK_STOPWORDS = frozenset(
    {
        "ada", "adalah", "adanya", "adapun", "agak", "agar", "akan", "akhiri",
        "akhirnya", "aku", "amat", "anda", "antar", "antara", "apa", "apabila",
        "apakah", "apalagi", "atau", "atas", "awal", "bagai", "bagaikan",
        "bagaimana", "bagi", "bagian", "bahkan", "bahwa", "baik", "bakal",
        "balik", "banyak", "baru", "bawah", "beberapa", "begini", "begitu",
        "belakang", "belum", "benar", "berada", "berapa", "berikut", "bersama",
        "besar", "bila", "bisa", "boleh", "buat", "bukan", "bulan", "cara",
        "cukup", "dalam", "dan", "dapat", "dari", "daripada", "datang",
        "dekat", "demi", "demikian", "dengan", "depan", "di", "dia", "diri",
        "dirinya", "dua", "dulu", "empat", "enggak", "entah", "guna", "hal",
        "hampir", "hanya", "hari", "harus", "hendak", "hingga", "ia", "ialah",
        "ibu", "ikut", "ingat", "ingin", "ini", "itu", "jadi", "jangan",
        "jauh", "jika", "juga", "jumlah", "justru", "kala", "kalau", "kali",
        "kami", "kamu", "kapan", "karena", "kata", "ke", "kecil", "kedua",
        "keluar", "kembali", "kemudian", "kenapa", "kepada", "ketika", "kini",
        "kira", "kita", "kok", "kurang", "lagi", "lain", "lainnya", "lalu",
        "lama", "langsung", "lanjut", "lebih", "lewat", "lima", "luar",
        "maka", "makan", "makin", "malah", "mampu", "mana", "masa", "masih",
        "masing", "mau", "maupun", "melainkan", "melalui", "memang", "memberi",
        "membuat", "memiliki", "mempunyai", "menjadi", "menurut", "mereka",
        "merupakan", "meski", "meskipun", "misal", "mulai", "mungkin",
        "nah", "naik", "namun", "nanti", "nya", "oleh", "orang", "pada",
        "padahal", "paling", "panjang", "pantas", "para", "pasti", "per",
        "perlu", "pernah", "pertama", "pihak", "pula", "pun", "punya", "rasa",
        "rata", "rupanya", "saat", "saja", "saling", "sama", "sambil",
        "sampai", "sana", "sangat", "satu", "saya", "sebab", "sebagai",
        "sebagian", "sebaiknya", "sebelum", "sebuah", "secara", "sedang",
        "sedangkan", "sedikit", "segera", "sehingga", "sejak", "sejauh",
        "sekali", "sekarang", "sekitar", "selain", "selalu", "selama",
        "seluruh", "semakin", "sementara", "sempat", "semua", "sendiri",
        "seolah", "seorang", "seperti", "sering", "serta", "sesuai", "sesuatu",
        "setelah", "setiap", "setidaknya", "siapa", "sini", "situ", "suatu",
        "sudah", "supaya", "tadi", "tahu", "tak", "tanpa", "tapi", "telah",
        "tempat", "tengah", "tentang", "tentu", "tepat", "terjadi", "terlalu",
        "termasuk", "ternyata", "tersebut", "terus", "tetap", "tetapi", "tiap",
        "tidak", "tiga", "tinggi", "turut", "umum", "untuk", "usai", "waktu",
        "walau", "walaupun", "wong", "yaitu", "yakni", "yang",
    }
)


def _load_indonesian_stopwords() -> frozenset[str]:
    try:
        from nltk.corpus import stopwords

        return frozenset(stopwords.words("indonesian"))
    except Exception:
        return _FALLBACK_STOPWORDS


BASE_STOPWORDS: frozenset[str] = _load_indonesian_stopwords()
CATALOG_STOPWORDS: frozenset[str] = BASE_STOPWORDS | frozenset(
    {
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
)

_TOKEN_RE = re.compile(r"[a-z]{2,}")
_STEMMER = StemmerFactory().create_stemmer()
DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "glints_jobs_indonesia.csv"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "tfidf_recommender.joblib"
_STEM_CACHE_PATH = Path(__file__).resolve().parent / "data" / ".stem_cache_id.json"


def _load_stem_cache() -> dict[str, str]:
    if _STEM_CACHE_PATH.exists():
        try:
            data = json.loads(_STEM_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except Exception:
            pass
    return {}


_STEM_CACHE: dict[str, str] = _load_stem_cache()


def _save_stem_cache() -> None:
    try:
        _STEM_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        _STEM_CACHE_PATH.write_text(
            json.dumps(_STEM_CACHE, ensure_ascii=False), encoding="utf-8"
        )
    except OSError:
        pass


def _stem_word(word: str) -> str:
    cached = _STEM_CACHE.get(word)
    if cached is not None:
        return cached
    stemmed = _STEMMER.stem(word)
    _STEM_CACHE[word] = stemmed
    return stemmed


def preprocess_text(text: str, use_catalog_stopwords: bool = True) -> str:
    """Jalankan case folding, tokenisasi, stopword removal Indonesia, dan stemming Sastrawi."""
    if not text:
        return ""
    stop_set = CATALOG_STOPWORDS if use_catalog_stopwords else BASE_STOPWORDS
    tokens = _TOKEN_RE.findall(text.lower())
    stems: list[str] = []
    for tok in tokens:
        if tok in stop_set:
            continue
        stemmed = _stem_word(tok)
        if len(stemmed) >= 2:
            stems.append(stemmed)
    return " ".join(stems)


def preprocess_detailed(text: str, use_catalog_stopwords: bool = True) -> dict[str, Any]:
    """Kembalikan rincian setiap tahap preprocessing untuk inspeksi dan simulasi."""
    stop_set = CATALOG_STOPWORDS if use_catalog_stopwords else BASE_STOPWORDS
    case_folded = (text or "").lower()
    tokens = _TOKEN_RE.findall(case_folded)
    filtered_tokens: list[str] = []
    removed_stopwords: list[str] = []
    for tok in tokens:
        if tok in stop_set:
            removed_stopwords.append(tok)
        else:
            filtered_tokens.append(tok)
    stemmed_tokens = [s for tok in filtered_tokens if len(s := _stem_word(tok)) >= 2]
    return {
        "raw": text or "",
        "case_folded": case_folded,
        "tokens": tokens,
        "filtered_tokens": filtered_tokens,
        "removed_stopwords": removed_stopwords,
        "stemmed_tokens": stemmed_tokens,
        "final_text": " ".join(stemmed_tokens),
    }


class IndonesianJobRecommender:
    """Mesin rekomendasi lowongan kerja Indonesia berbasis deskripsi (TF-IDF + Cosine Similarity)."""

    def __init__(
        self,
        csv_path: str | Path = DEFAULT_DATA_PATH,
        model_path: str | Path | None = DEFAULT_MODEL_PATH,
        rebuild: bool = False,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.model_path = Path(model_path) if model_path is not None else None
        t0 = time.perf_counter()

        if not rebuild and self.model_path is not None and self.model_path.exists():
            bundle = joblib.load(self.model_path)
            self.df = bundle["catalog_df"].copy()
            self.vectorizer = bundle["vectorizer"]
            self.tfidf_matrix = bundle["tfidf_matrix"]
            self.feature_names: np.ndarray = self.vectorizer.get_feature_names_out()
            self.idf_values: np.ndarray = self.vectorizer.idf_
            self.stats: dict[str, Any] = dict(bundle["stats"])
            self.stats["build_time_sec"] = round(time.perf_counter() - t0, 3)
            return

        raw_df = pd.read_csv(self.csv_path)
        self.df = raw_df.fillna("").copy()

        cache_size_before = len(_STEM_CACHE)
        descriptions = self.df["description"].astype(str).tolist()
        clean_descriptions = [
            preprocess_text(desc, use_catalog_stopwords=True) for desc in descriptions
        ]
        if len(_STEM_CACHE) > cache_size_before:
            _save_stem_cache()

        self.df["clean_description"] = clean_descriptions

        self.vectorizer = TfidfVectorizer(
            min_df=2,
            ngram_range=(1, 2),
            smooth_idf=True,
            norm="l2",
            sublinear_tf=False,
            token_pattern=r"(?u)\b[a-z]{2,}\b",
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(clean_descriptions)
        self.feature_names = self.vectorizer.get_feature_names_out()
        self.idf_values = self.vectorizer.idf_

        t1 = time.perf_counter()

        num_docs, vocab_size = self.tfidf_matrix.shape
        nnz = int(self.tfidf_matrix.nnz)
        sparse_bytes = (
            self.tfidf_matrix.data.nbytes
            + self.tfidf_matrix.indices.nbytes
            + self.tfidf_matrix.indptr.nbytes
        )
        dense_bytes = num_docs * vocab_size * 8
        sparse_mb = sparse_bytes / (1024**2)
        dense_mb = dense_bytes / (1024**2)
        saving_pct = (
            (1.0 - (sparse_bytes / dense_bytes)) * 100.0 if dense_bytes else 0.0
        )
        sparsity_pct = (1.0 - (nnz / (num_docs * vocab_size))) * 100.0

        self.stats = {
            "num_docs": int(num_docs),
            "vocab_size": int(vocab_size),
            "nnz": nnz,
            "build_time_sec": round(t1 - t0, 3),
            "sparse_mem_mb": round(sparse_mb, 2),
            "dense_equiv_mb": round(dense_mb, 2),
            "mem_saving_pct": round(saving_pct, 2),
            "sparsity_pct": round(sparsity_pct, 2),
        }

        if self.model_path is not None:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            cols_save = [
                "job_title",
                "company_name",
                "location",
                "job_type",
                "experience_level",
                "education_req",
                "salary_range",
                "category",
                "description",
                "clean_description",
            ]
            joblib.dump(
                {
                    "catalog_df": self.df[cols_save].copy(),
                    "vectorizer": self.vectorizer,
                    "tfidf_matrix": self.tfidf_matrix,
                    "stats": self.stats,
                },
                self.model_path,
                compress=3,
            )

    def _top_contributing_terms(
        self, vec_a, vec_b, limit: int = 5
    ) -> list[dict[str, Any]]:
        prod = vec_a.multiply(vec_b)
        if prod.nnz == 0:
            return []
        order = np.argsort(prod.data)[::-1][:limit]
        terms: list[dict[str, Any]] = []
        for pos in order:
            feat_idx = int(prod.indices[pos])
            contrib = float(prod.data[pos])
            raw_feat = str(self.feature_names[feat_idx])
            terms.append(
                {
                    "feature": raw_feat,
                    "contribution": round(contrib, 4),
                }
            )
        return terms

    def _row_to_item(
        self, idx: int, score: float, shared_terms: list[dict[str, Any]]
    ) -> dict[str, Any]:
        row = self.df.iloc[idx]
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
        t0 = time.perf_counter()
        trace = preprocess_detailed(query, use_catalog_stopwords=True)
        cleaned_query = trace["final_text"]
        q_vec = self.vectorizer.transform([cleaned_query])

        if not cleaned_query or q_vec.nnz == 0:
            t1 = time.perf_counter()
            return {
                "results": [],
                "latency_ms": round((t1 - t0) * 1000.0, 2),
                "query_trace": trace,
            }

        sims = cosine_similarity(q_vec, self.tfidf_matrix).flatten()
        valid_indices = np.where(sims > 0.0)[0]

        results: list[dict[str, Any]] = []
        if len(valid_indices) > 0:
            sorted_valid = valid_indices[np.argsort(sims[valid_indices])[::-1][:top_k]]
            for idx in sorted_valid:
                shared = self._top_contributing_terms(
                    q_vec, self.tfidf_matrix[int(idx)], limit=5
                )
                results.append(self._row_to_item(int(idx), float(sims[idx]), shared))

        t1 = time.perf_counter()
        return {
            "results": results,
            "latency_ms": round((t1 - t0) * 1000.0, 2),
            "query_trace": trace,
        }


SIMULATION_CORPUS: list[dict[str, str]] = [
    {
        "kode": "D1",
        "judul": "Admin Keuangan",
        "tipe": "Administrative Staff",
        "teks": "Mengelola laporan keuangan pembukuan mutasi rekening bank dan menguasai Microsoft Excel.",
    },
    {
        "kode": "D2",
        "judul": "Admin Gudang",
        "tipe": "Logistics",
        "teks": "Mencatat keluar masuk stok barang gudang serta membuat laporan inventaris dengan Excel.",
    },
    {
        "kode": "D3",
        "judul": "Perawat Klinik",
        "tipe": "Healthcare",
        "teks": "Melayani pemeriksaan pasien rumah sakit memiliki surat tanda registrasi perawat aktif.",
    },
    {
        "kode": "D4",
        "judul": "Supir Pengiriman",
        "tipe": "Transportation",
        "teks": "Mengantar barang logistik ke pelanggan tepat waktu memiliki surat izin mengemudi aktif.",
    },
    {
        "kode": "D5",
        "judul": "Editor Video Konten",
        "tipe": "Marketing",
        "teks": "Membuat konsep ide kreatif dan mengedit video konten media sosial perusahaan.",
    },
]

SIMULATION_QUERY: dict[str, str] = {
    "kode": "Q",
    "judul": "Profil Pencari Kerja",
    "tipe": "Input Pencarian",
    "teks": "menguasai pembukuan laporan keuangan stok barang dan excel",
}


def compute_simulation_python() -> dict[str, Any]:
    """Hitung simulasi korpus mini dengan scikit-learn untuk verifikasi Excel."""
    doc_details = [
        {**doc, **preprocess_detailed(doc["teks"], use_catalog_stopwords=False)}
        for doc in SIMULATION_CORPUS
    ]
    query_detail = {
        **SIMULATION_QUERY,
        **preprocess_detailed(SIMULATION_QUERY["teks"], use_catalog_stopwords=False),
    }

    vocab_set: set[str] = set()
    for item in doc_details:
        vocab_set.update(item["stemmed_tokens"])
    vocab_sorted = sorted(vocab_set)

    corpus_strings = [item["final_text"] for item in doc_details]
    query_string = query_detail["final_text"]

    vec = TfidfVectorizer(
        vocabulary=vocab_sorted,
        smooth_idf=True,
        norm="l2",
        sublinear_tf=False,
        token_pattern=r"(?u)\b[a-z]{2,}\b",
    )
    doc_norm_mat = vec.fit_transform(corpus_strings).toarray()
    query_norm_vec = vec.transform([query_string]).toarray()[0]

    all_tokens_lists = [item["stemmed_tokens"] for item in doc_details] + [
        query_detail["stemmed_tokens"]
    ]
    col_codes = [item["kode"] for item in doc_details] + [query_detail["kode"]]

    tf_matrix = np.zeros((len(vocab_sorted), len(col_codes)), dtype=int)
    for t_idx, term in enumerate(vocab_sorted):
        for c_idx, toks in enumerate(all_tokens_lists):
            tf_matrix[t_idx, c_idx] = toks.count(term)

    n_docs = len(doc_details)
    df_arr = (tf_matrix[:, :n_docs] > 0).sum(axis=1)
    idf_arr = vec.idf_

    raw_tfidf = tf_matrix.astype(float) * idf_arr[:, None]
    norms = np.sqrt((raw_tfidf**2).sum(axis=0))
    norm_tfidf = np.where(norms > 0, raw_tfidf / norms, 0.0)

    # Cocokkan matriks L2 manual terhadap output scikit-learn
    sklearn_combined = np.vstack([doc_norm_mat, query_norm_vec]).T
    assert np.allclose(norm_tfidf, sklearn_combined, atol=1e-12)

    w_q_raw = raw_tfidf[:, -1]
    norm_q = float(norms[-1])
    dot_raw = (raw_tfidf[:, :n_docs] * w_q_raw[:, None]).sum(axis=0)
    cos_sims = cosine_similarity(query_norm_vec.reshape(1, -1), doc_norm_mat)[0]

    ranks_series = pd.Series(cos_sims).rank(ascending=False, method="min").astype(int)

    summary_rows: list[dict[str, Any]] = []
    for i, item in enumerate(doc_details):
        summary_rows.append(
            {
                "Kode": item["kode"],
                "Judul": item["judul"],
                "Dot Product (Mentah)": float(dot_raw[i]),
                "||Q||": norm_q,
                "||Di||": float(norms[i]),
                "Cosine Similarity": float(cos_sims[i]),
                "Persentase (%)": round(float(cos_sims[i]) * 100.0, 2),
                "Peringkat": int(ranks_series.iloc[i]),
                "Keputusan": "Direkomendasikan"
                if int(ranks_series.iloc[i]) <= 3
                else "Tidak Direkomendasikan",
            }
        )

    tf_df = pd.DataFrame(tf_matrix, columns=col_codes)
    tf_df.insert(0, "Term", vocab_sorted)
    tf_df["DF"] = df_arr
    tf_df["IDF"] = np.round(idf_arr, 6)

    norm_df = pd.DataFrame(np.round(norm_tfidf, 6), columns=col_codes)
    norm_df.insert(0, "Term", vocab_sorted)

    contrib_matrix = norm_tfidf[:, :n_docs] * norm_tfidf[:, -1:]
    contrib_df = pd.DataFrame(
        np.round(contrib_matrix, 6), columns=[d["kode"] for d in doc_details]
    )
    contrib_df.insert(0, "Term", vocab_sorted)

    return {
        "doc_details": doc_details,
        "query_detail": query_detail,
        "vocab": vocab_sorted,
        "tf_matrix": tf_matrix,
        "df_arr": df_arr,
        "idf_arr": idf_arr,
        "raw_tfidf": raw_tfidf,
        "norms": norms,
        "norm_tfidf": norm_tfidf,
        "dot_raw": dot_raw,
        "cos_sims": cos_sims,
        "ranks": ranks_series.tolist(),
        "tf_df": tf_df,
        "norm_df": norm_df,
        "contrib_df": contrib_df,
        "summary_df": pd.DataFrame(summary_rows),
    }
