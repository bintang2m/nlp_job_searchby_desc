from __future__ import annotations

from pathlib import Path

from nbclient import NotebookClient
import nbformat as nbf

ROOT_DIR = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = ROOT_DIR / "pemodelan_tfidf.ipynb"


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {
        "name": "python",
        "version": "3.12",
    }

    cells = []

    # Title & Overview
    cells.append(
        nbf.v4.new_markdown_cell(
            """# Pemodelan Sistem Rekomendasi Lowongan Kerja Indonesia (TF-IDF & Cosine Similarity)

Notebook ini mendokumentasikan seluruh alur pemodelan Natural Language Processing (NLP) secara transparan dan bertahap:

1. **Instalasi Modul**: Memastikan seluruh pustaka yang dibutuhkan (`numpy`, `pandas`, `matplotlib`, `scikit-learn`, `nltk`, `PySastrawi`, `joblib`, `flask`) dan korpus `stopwords` NLTK tersedia di kernel Python aktif.
2. **Eksplorasi Dataset Publik**: Memeriksa dataset lowongan kerja Glints Indonesia (`data/glints_jobs_indonesia.csv`) berisi 5.000 lowongan unik berbahasa Indonesia.
3. **Text Preprocessing Bahasa Indonesia**: Case folding, tokenisasi alfabet, penghapusan stopword Bahasa Indonesia (`nltk`) + kata template lowongan, serta stemming Nazief-Adriani (`PySastrawi`) dengan cache kata agar proses muat ulang cepat.
4. **Pembobotan TF-IDF & Matriks Sparse CSR**: Mengubah seluruh deskripsi pekerjaan menjadi vektor TF-IDF ternormalisasi $L_2$ dan membandingkan konsumsi memori *Sparse CSR* terhadap matriks *Dense Float64* (efisien untuk CPU standar tanpa GPU).
5. **Uji Coba Rekomendasi Lowongan Kerja**: Mensimulasikan input keahlian/pengalaman dari pengguna dalam Bahasa Indonesia.
6. **Ekspor Model**: Menyimpan artefak `models/tfidf_recommender.joblib` agar dapat langsung dimuat oleh aplikasi web (`app.py`)."""
        )
    )

    # Section 0: Install Dependencies
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 0. Instalasi Modul yang Dibutuhkan"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import importlib.util
import subprocess
import sys

REQUIRED_PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "sklearn": "scikit-learn",
    "nltk": "nltk",
    "Sastrawi": "PySastrawi",
    "joblib": "joblib",
    "flask": "flask",
}

missing = [
    pip_name
    for mod_name, pip_name in REQUIRED_PACKAGES.items()
    if importlib.util.find_spec(mod_name) is None
]
if missing:
    print("Menginstal modul yang belum tersedia:", ", ".join(missing))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import nltk
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

print("Semua modul siap digunakan pada:", sys.executable)"""
        )
    )

    # Section 1: EDA
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 1. Eksplorasi Dataset (`glints_jobs_indonesia.csv`)"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """import json
from pathlib import Path
import re
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path("data/glints_jobs_indonesia.csv")
df = pd.read_csv(DATA_PATH).fillna("")

print(f"Dimensi dataset   : {df.shape[0]} baris x {df.shape[1]} kolom")
print(f"Nama kolom        : {list(df.columns)}")
print(f"Jumlah kategori   : {df['category'].nunique()}")
print("\\nTop 10 Kategori Lowongan:")
print(df["category"].value_counts().head(10))

display(df[["job_title", "company_name", "location", "category", "description"]].head(5))"""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """%matplotlib inline

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))

top_cats = df["category"].value_counts().head(10)[::-1]
axes[0].barh(top_cats.index, top_cats.values, color="#2563EB", edgecolor="#0F172A")
axes[0].set_title("10 Kategori Lowongan Terbanyak")
axes[0].set_xlabel("Jumlah Lowongan")
for idx, val in enumerate(top_cats.values):
    axes[0].text(val + 2, idx, str(val), va="center", fontsize=8.5)
axes[0].set_xlim(0, max(top_cats.values) + 22)

char_lengths = df["description"].str.len()
axes[1].hist(char_lengths, bins=25, color="#334155", edgecolor="#FFFFFF")
axes[1].axvline(char_lengths.mean(), color="#2563EB", linestyle="--", linewidth=1.6, label=f"Rata-rata: {char_lengths.mean():.0f} karakter")
axes[1].set_title("Distribusi Panjang Karakter Deskripsi Pekerjaan")
axes[1].set_xlabel("Jumlah Karakter")
axes[1].set_ylabel("Frekuensi Lowongan")
axes[1].legend()

plt.tight_layout()
plt.show()"""
        )
    )

    # Section 2: Preprocessing
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Text Preprocessing Bahasa Indonesia

Tahapan pembersihan teks yang diterapkan pada kolom `description`:
1. **Case Folding**: Mengubah seluruh huruf menjadi huruf kecil.
2. **Tokenisasi Alfabet**: Mengambil token huruf `[a-z]{2,}` (minimal 2 huruf).
3. **Stopword Removal**: Membuang kata hubung/umum Bahasa Indonesia (`nltk.corpus.stopwords`) serta kata template lowongan (`deskripsi`, `pekerjaan`, `kualifikasi`, `persyaratan`, `tanggung`, `jawab`, `lowongan`, `perusahaan`, `kandidat`, `posisi`, `benefit`).
4. **Stemming Sastrawi (`PySastrawi`)**: Mengubah kata berimbuhan menjadi kata dasar menggunakan algoritma Nazief-Adriani dengan memoization cache (`data/.stem_cache_id.json`)."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """try:
    from nltk.corpus import stopwords
    BASE_STOPWORDS = set(stopwords.words("indonesian"))
except Exception:
    BASE_STOPWORDS = {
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

CATALOG_STOPWORDS = BASE_STOPWORDS | {
    "deskripsi", "pekerjaan", "kualifikasi", "persyaratan",
    "tanggung", "jawab", "lowongan", "perusahaan",
    "kandidat", "posisi", "benefit",
}

TOKEN_RE = re.compile(r"[a-z]{2,}")
STEMMER = StemmerFactory().create_stemmer()
STEM_CACHE_PATH = Path("data/.stem_cache_id.json")

STEM_CACHE = {}
if STEM_CACHE_PATH.exists():
    STEM_CACHE = json.loads(STEM_CACHE_PATH.read_text(encoding="utf-8"))


def stem_word(word: str) -> str:
    if word in STEM_CACHE:
        return STEM_CACHE[word]
    stemmed = STEMMER.stem(word)
    STEM_CACHE[word] = stemmed
    return stemmed


def preprocess_detailed(text: str, use_catalog_stopwords: bool = True) -> dict:
    stop_set = CATALOG_STOPWORDS if use_catalog_stopwords else BASE_STOPWORDS
    case_folded = (text or "").lower()
    tokens = TOKEN_RE.findall(case_folded)
    filtered_tokens = []
    removed_stopwords = []
    for tok in tokens:
        if tok in stop_set:
            removed_stopwords.append(tok)
        else:
            filtered_tokens.append(tok)
    stemmed_tokens = []
    for tok in filtered_tokens:
        kata_dasar = stem_word(tok)
        if len(kata_dasar) >= 2:
            stemmed_tokens.append(kata_dasar)
    return {
        "raw": text or "",
        "case_folded": case_folded,
        "tokens": tokens,
        "removed_stopwords": removed_stopwords,
        "filtered_tokens": filtered_tokens,
        "stemmed_tokens": stemmed_tokens,
        "final_text": " ".join(stemmed_tokens),
    }


def preprocess_text(text: str, use_catalog_stopwords: bool = True) -> str:
    return preprocess_detailed(text, use_catalog_stopwords=use_catalog_stopwords)["final_text"]


# Demonstrasi tahap demi tahap pada lowongan pertama
sample_title = df.iloc[0]["job_title"]
sample_trace = preprocess_detailed(df.iloc[0]["description"], use_catalog_stopwords=True)
print(f"Contoh Lowongan: {sample_title}")
print("1. Teks Asli (200 char):", sample_trace["raw"][:200], "...")
print("2. Token Awal (15)     :", sample_trace["tokens"][:15])
print("3. Stopword Dibuang(10):", sample_trace["removed_stopwords"][:10])
print("4. Hasil Stemming (15) :", sample_trace["stemmed_tokens"][:15])

# Terapkan preprocessing ke seluruh 5.000 deskripsi lowongan
t0 = time.perf_counter()
cache_before = len(STEM_CACHE)
df["clean_description"] = [
    preprocess_text(desc, use_catalog_stopwords=True)
    for desc in df["description"].astype(str)
]
if len(STEM_CACHE) > cache_before:
    STEM_CACHE_PATH.write_text(json.dumps(STEM_CACHE, ensure_ascii=False), encoding="utf-8")
prep_time = time.perf_counter() - t0
print(f"\\nPreprocessing 5.000 deskripsi selesai dalam {prep_time:.3f} detik (ukuran cache kata: {len(STEM_CACHE):,}).")

display(df[["job_title", "category", "clean_description"]].head(5))"""
        )
    )

    # Section 3: TF-IDF & Sparse Matrix
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Pembobotan TF-IDF & Efisiensi Matriks Sparse CSR

Formulasi pembobotan yang digunakan mengacu `scikit-learn` (`smooth_idf=True`, `norm='l2'`):

$$\\text{IDF}(t) = \\ln\\left(\\frac{1 + N}{1 + \\text{DF}(t)}\\right) + 1$$

$$W(t, d) = \\text{TF}(t, d) \\times \\text{IDF}(t), \\qquad \\hat{W}(t, d) = \\frac{W(t, d)}{\\sqrt{\\sum_{k} W(k, d)^2}}$$

Konfigurasi `min_df=2` dan `ngram_range=(1, 2)` digunakan untuk menangkap kata tunggal sekaligus frasa dua kata (bigram seperti `microsoft excel`, `surat tanda`, `media sosial`), sembari membuang kata langka yang hanya muncul sekali agar memori tetap ramping."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """t_vec0 = time.perf_counter()
vectorizer = TfidfVectorizer(
    min_df=2,
    ngram_range=(1, 2),
    smooth_idf=True,
    norm="l2",
    sublinear_tf=False,
    token_pattern=r"(?u)\\b[a-z]{2,}\\b",
)
tfidf_matrix = vectorizer.fit_transform(df["clean_description"])
vec_time = time.perf_counter() - t_vec0

feature_names = vectorizer.get_feature_names_out()
idf_values = vectorizer.idf_
num_docs, vocab_size = tfidf_matrix.shape
nnz = int(tfidf_matrix.nnz)

sparse_bytes = tfidf_matrix.data.nbytes + tfidf_matrix.indices.nbytes + tfidf_matrix.indptr.nbytes
dense_bytes = num_docs * vocab_size * 8
sparse_mb = sparse_bytes / (1024 ** 2)
dense_mb = dense_bytes / (1024 ** 2)
mem_saving_pct = (1.0 - (sparse_bytes / dense_bytes)) * 100.0
sparsity_pct = (1.0 - (nnz / (num_docs * vocab_size))) * 100.0

stats = {
    "num_docs": int(num_docs),
    "vocab_size": int(vocab_size),
    "nnz": nnz,
    "build_time_sec": round(prep_time + vec_time, 3),
    "sparse_mem_mb": round(sparse_mb, 2),
    "dense_equiv_mb": round(dense_mb, 2),
    "mem_saving_pct": round(mem_saving_pct, 2),
    "sparsity_pct": round(sparsity_pct, 2),
}

print(f"Dimensi Matriks TF-IDF : {num_docs} lowongan x {vocab_size:,} term")
print(f"Entri tak-nol (nnz)    : {nnz:,} (sparsity: {sparsity_pct:.2f}%)")
print(f"Memori Sparse CSR      : {sparse_mb:.2f} MB vs Dense Float64: {dense_mb:.2f} MB (hemat {mem_saving_pct:.2f}%)")

idf_df = pd.DataFrame({"Term": feature_names, "IDF": np.round(idf_values, 4)})
print("\\n10 Term dengan IDF terendah (paling umum di deskripsi lowongan):")
display(idf_df.sort_values("IDF", ascending=True).head(10).reset_index(drop=True))

bigrams_df = idf_df[idf_df["Term"].str.contains(" ")].sort_values("IDF", ascending=True).head(10).reset_index(drop=True)
print("10 Contoh Bigram teratas:")
display(bigrams_df)"""
        )
    )

    # Section 4: Query Testing
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 4. Uji Coba Pencarian Lowongan Kerja (Cosine Similarity)"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """def cari_lowongan(query: str, top_k: int = 5) -> pd.DataFrame:
    cleaned = preprocess_text(query, use_catalog_stopwords=True)
    q_vec = vectorizer.transform([cleaned])
    if not cleaned or q_vec.nnz == 0:
        return pd.DataFrame()

    sims = cosine_similarity(q_vec, tfidf_matrix).flatten()
    ranked_idx = np.argsort(sims)[::-1]

    rows = []
    for idx in ranked_idx[:top_k]:
        score = float(sims[idx])
        if score <= 0.0:
            break
        kontribusi = q_vec.multiply(tfidf_matrix[int(idx)]).toarray().flatten()
        kata_cocok = []
        for pos in np.argsort(kontribusi)[::-1][:4]:
            if kontribusi[pos] > 0:
                kata_cocok.append(feature_names[pos])
        matched = ", ".join(kata_cocok)
        rows.append(
            {
                "Peringkat": len(rows) + 1,
                "Posisi": df.iloc[idx]["job_title"],
                "Perusahaan": df.iloc[idx]["company_name"],
                "Lokasi": df.iloc[idx]["location"],
                "Kategori": df.iloc[idx]["category"],
                "Skor Cosine": round(score, 4),
                "Kecocokan (%)": round(score * 100.0, 2),
                "Kata Kunci Cocok": matched,
            }
        )
    return pd.DataFrame(rows)


test_queries = [
    "menguasai administrasi perkantoran microsoft excel data entry dan laporan keuangan",
    "perawat lulusan keperawatan memiliki str aktif berpengalaman di rumah sakit",
    "kreatif membuat ide konten edit video tiktok instagram media sosial",
]

for q in test_queries:
    print(f'Query: "{q}"')
    display(cari_lowongan(q, top_k=5))"""
        )
    )

    # Section 5: Save Model Artifact
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 5. Simpan Model untuk Aplikasi Web (`models/tfidf_recommender.joblib`)"
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """MODEL_PATH = Path("models/tfidf_recommender.joblib")
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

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

bundle = {
    "catalog_records": df[cols_save].astype(str).to_dict(orient="records"),
    "vectorizer": vectorizer,
    "tfidf_matrix": tfidf_matrix,
    "stats": stats,
}
joblib.dump(bundle, MODEL_PATH, compress=3)

size_kb = MODEL_PATH.stat().st_size / 1024.0
print(f"Model berhasil disimpan ke: {MODEL_PATH.resolve()}")
print(f"Ukuran berkas model       : {size_kb:.1f} KB ({size_kb / 1024.0:.2f} MB)")"""
        )
    )

    nb["cells"] = cells
    return nb


def main() -> None:
    nb = build_notebook()
    client = NotebookClient(
        nb,
        timeout=240,
        kernel_name="python3",
        resources={"metadata": {"path": str(ROOT_DIR)}},
    )
    client.execute()
    with NOTEBOOK_PATH.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Executed and saved notebook: {NOTEBOOK_PATH}")


if __name__ == "__main__":
    main()
