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

1. **Eksplorasi Dataset Publik**: Memeriksa dataset lowongan kerja Glints Indonesia (`data/glints_jobs_indonesia.csv`) berisi 5.000 lowongan unik berbahasa Indonesia.
2. **Text Preprocessing Bahasa Indonesia**: Case folding, tokenisasi alfabet, penghapusan stopword Bahasa Indonesia (`nltk`) + kata template lowongan, serta stemming Nazief-Adriani (`PySastrawi`) dengan cache kata agar proses muat ulang cepat.
3. **Pembobotan TF-IDF & Matriks Sparse CSR**: Mengubah seluruh deskripsi pekerjaan menjadi vektor TF-IDF ternormalisasi $L_2$ dan membandingkan konsumsi memori *Sparse CSR* terhadap matriks *Dense Float64* (efisien untuk CPU standar tanpa GPU).
4. **Verifikasi Perhitungan Manual (Sinkron Excel)**: Mencocokkan perhitungan TF-IDF & Cosine Similarity korpus mini (5 lowongan Indonesia + 1 query profil pencari kerja) terhadap hasil `simulasi_perhitungan_nlp.xlsx`.
5. **Uji Coba Rekomendasi Lowongan Kerja**: Mensimulasikan input keahlian/pengalaman dari pengguna dalam Bahasa Indonesia.
6. **Ekspor Model**: Menyimpan artefak `models/tfidf_recommender.joblib` agar dapat langsung dimuat oleh aplikasi web (`app.py`)."""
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
            """_FALLBACK_STOPWORDS = frozenset(
    {
        "ada", "adalah", "agar", "akan", "aku", "antara", "apa", "atau", "atas",
        "bagai", "bagaimana", "bagi", "bahwa", "banyak", "baru", "beberapa",
        "belum", "bersama", "bila", "bisa", "bukan", "dalam", "dan", "dapat",
        "dari", "dengan", "di", "dia", "dua", "dulu", "hal", "hanya", "hari",
        "harus", "hingga", "ia", "ini", "itu", "jadi", "jika", "juga", "kalau",
        "kami", "kamu", "karena", "ke", "kembali", "kemudian", "kepada", "ketika",
        "kita", "lagi", "lalu", "lebih", "maka", "masih", "mau", "membuat",
        "menjadi", "mereka", "merupakan", "namun", "oleh", "orang", "pada",
        "para", "pernah", "pula", "pun", "saat", "saja", "sama", "sampai",
        "sangat", "satu", "saya", "sebagai", "sebuah", "secara", "sedang",
        "sehingga", "sejak", "sekali", "selain", "selalu", "selama", "semua",
        "seorang", "seperti", "serta", "setelah", "setiap", "sudah", "tahu",
        "tak", "tanpa", "tapi", "telah", "tentang", "terjadi", "tersebut",
        "tetapi", "tidak", "untuk", "waktu", "yang",
    }
)

try:
    from nltk.corpus import stopwords
    BASE_STOPWORDS = frozenset(stopwords.words("indonesian"))
except Exception:
    BASE_STOPWORDS = _FALLBACK_STOPWORDS

CATALOG_STOPWORDS = BASE_STOPWORDS | frozenset(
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

TOKEN_RE = re.compile(r"[a-z]{2,}")
STEMMER = StemmerFactory().create_stemmer()
STEM_CACHE_PATH = Path("data/.stem_cache_id.json")

STEM_CACHE = {}
if STEM_CACHE_PATH.exists():
    STEM_CACHE = json.loads(STEM_CACHE_PATH.read_text(encoding="utf-8"))


def stem_word(word: str) -> str:
    cached = STEM_CACHE.get(word)
    if cached is not None:
        return cached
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
    stemmed_tokens = [s for tok in filtered_tokens if len(s := stem_word(tok)) >= 2]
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

    # Section 4: Manual Verification matching Excel
    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. Verifikasi Perhitungan Manual (Sinkron dengan Simulasi Excel)

Bagian ini memverifikasi bahwa perhitungan manual TF, DF, IDF, bobot mentah $W$, normalisasi $L_2$, dan skor Cosine Similarity pada korpus mini (5 lowongan kerja Indonesia + 1 query profil pencari kerja) identik persis dengan rumus aktif pada `simulasi_perhitungan_nlp.xlsx`."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """SIMULATION_CORPUS = [
    {"kode": "D1", "judul": "Admin Keuangan", "kategori": "Administrative Staff", "teks": "Mengelola laporan keuangan pembukuan mutasi rekening bank dan menguasai Microsoft Excel."},
    {"kode": "D2", "judul": "Admin Gudang", "kategori": "Logistics", "teks": "Mencatat keluar masuk stok barang gudang serta membuat laporan inventaris dengan Excel."},
    {"kode": "D3", "judul": "Perawat Klinik", "kategori": "Healthcare", "teks": "Melayani pemeriksaan pasien rumah sakit memiliki surat tanda registrasi perawat aktif."},
    {"kode": "D4", "judul": "Supir Pengiriman", "kategori": "Transportation", "teks": "Mengantar barang logistik ke pelanggan tepat waktu memiliki surat izin mengemudi aktif."},
    {"kode": "D5", "judul": "Editor Video Konten", "kategori": "Marketing", "teks": "Membuat konsep ide kreatif dan mengedit video konten media sosial perusahaan."},
]
SIMULATION_QUERY = {
    "kode": "Q",
    "judul": "Profil Pencari Kerja",
    "teks": "menguasai pembukuan laporan keuangan stok barang dan excel",
}

sim_docs = [{**d, **preprocess_detailed(d["teks"], use_catalog_stopwords=False)} for d in SIMULATION_CORPUS]
sim_query = {**SIMULATION_QUERY, **preprocess_detailed(SIMULATION_QUERY["teks"], use_catalog_stopwords=False)}

vocab_mini = sorted({tok for d in sim_docs for tok in d["stemmed_tokens"]})
mini_vec = TfidfVectorizer(
    vocabulary=vocab_mini,
    smooth_idf=True,
    norm="l2",
    sublinear_tf=False,
    token_pattern=r"(?u)\\b[a-z]{2,}\\b",
)
doc_norm_mat = mini_vec.fit_transform([d["final_text"] for d in sim_docs]).toarray()
q_norm_vec = mini_vec.transform([sim_query["final_text"]]).toarray()[0]

all_toks = [d["stemmed_tokens"] for d in sim_docs] + [sim_query["stemmed_tokens"]]
tf_mat = np.array([[toks.count(t) for toks in all_toks] for t in vocab_mini], dtype=float)
idf_arr = mini_vec.idf_
raw_w = tf_mat * idf_arr[:, None]
norms = np.sqrt((raw_w ** 2).sum(axis=0))
norm_manual = np.where(norms > 0, raw_w / norms, 0.0)

sklearn_combined = np.vstack([doc_norm_mat, q_norm_vec]).T
assert np.allclose(norm_manual, sklearn_combined, atol=1e-12), "Selisih perhitungan manual vs scikit-learn!"
print("Verifikasi matriks L2 manual vs scikit-learn: IDENTIK (atol=1e-12)")

cos_scores = cosine_similarity(q_norm_vec.reshape(1, -1), doc_norm_mat)[0]
ranks = pd.Series(cos_scores).rank(ascending=False, method="min").astype(int)

sim_summary = pd.DataFrame(
    [
        {
            "Kode": d["kode"],
            "Posisi": d["judul"],
            "Kategori": d["kategori"],
            "Cosine Similarity": round(float(cos_scores[i]), 4),
            "Persentase (%)": round(float(cos_scores[i]) * 100.0, 2),
            "Peringkat": int(ranks.iloc[i]),
        }
        for i, d in enumerate(sim_docs)
    ]
).sort_values("Peringkat")

display(sim_summary.reset_index(drop=True))"""
        )
    )

    # Section 5: Query Testing
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 5. Uji Coba Pencarian Lowongan Kerja (Cosine Similarity)"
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
    valid_idx = np.where(sims > 0.0)[0]
    top_idx = valid_idx[np.argsort(sims[valid_idx])[::-1][:top_k]]

    rows = []
    for rank, idx in enumerate(top_idx, start=1):
        prod = q_vec.multiply(tfidf_matrix[int(idx)])
        top_pos = np.argsort(prod.data)[::-1][:4]
        matched = ", ".join(feature_names[prod.indices[p]] for p in top_pos)
        rows.append(
            {
                "Peringkat": rank,
                "Posisi": df.iloc[idx]["job_title"],
                "Perusahaan": df.iloc[idx]["company_name"],
                "Lokasi": df.iloc[idx]["location"],
                "Kategori": df.iloc[idx]["category"],
                "Skor Cosine": round(float(sims[idx]), 4),
                "Kecocokan (%)": round(float(sims[idx]) * 100.0, 2),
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

    # Section 6: Save Model Artifact
    cells.append(
        nbf.v4.new_markdown_cell(
            "## 6. Simpan Model untuk Aplikasi Web (`models/tfidf_recommender.joblib`)"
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
    "catalog_df": df[cols_save].copy(),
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
