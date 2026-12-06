# Sistem Rekomendasi Lowongan Kerja Indonesia (TF-IDF + Cosine Similarity)

Aplikasi Natural Language Processing (NLP) berbahasa Indonesia untuk mencocokkan profil, keahlian, atau minat kerja pengguna dengan lowongan pekerjaan di Indonesia (*Content-Based Matching* berbasis deskripsi dan kualifikasi). Proyek ini dirancang ringan di CPU standar sekaligus transparan untuk verifikasi matematis di Excel.

## Pemenuhan Ketentuan Tugas (`tugas.txt`)

1. **Aplikasi NLP sesuai sumber daya perangkat keras**: Memakai pembobotan **TF-IDF (Sparse CSR Matrix)** dan **Cosine Similarity** yang berjalan 100% di CPU tanpa GPU CUDA, dengan *memoized stem cache* (`data/.stem_cache_id.json`) dan model tersimpan (`models/tfidf_recommender.joblib`) sehingga waktu muat sangat cepat.
2. **Dataset publik & antarmuka interaktif**: Memanfaatkan subset bersih berbahasa Indonesia dari dataset publik Glints (`alflax77/glints-job-scraping` di Hugging Face) pada [glints_jobs_indonesia.csv](data/glints_jobs_indonesia.csv) (5.000 lowongan unik lintas kategori), dilengkapi antarmuka demo web berbasis **Flask + HTML/CSS/JavaScript**.
3. **Flowchart sistem**: Tersedia dalam resolusi tinggi di `docs/flowchart_sistem.png`, format vektor `docs/flowchart_sistem.svg`, serta dokumentasi Mermaid di `docs/FLOWCHART.md`.
4. **Simulasi perhitungan Excel**: Tersedia di `simulasi_perhitungan_nlp.xlsx` dengan 3 sheet terstruktur yang seluruh nilainya dihitung memakai rumus Excel aktif (`COUNTIF`, `COUNTA`, `LN`, `SQRT`, `SUMSQ`, `SUMPRODUCT`, `RANK`, `IF`, `SUM`) dan cocok identik dengan implementasi `scikit-learn`.

## Formulasi Matematis

1. **Term Frequency & Smoothed Inverse Document Frequency (mengacu `scikit-learn`)**:
   $$\text{IDF}(t) = \ln\left(\frac{1 + N}{1 + \text{DF}(t)}\right) + 1$$
2. **Pembobotan TF-IDF dan Normalisasi Vektor $L_2$**:
   $$W(t, d) = \text{TF}(t, d) \times \text{IDF}(t), \qquad \hat{W}(t, d) = \frac{W(t, d)}{\sqrt{\sum_{k} W(k, d)^2}}$$
3. **Cosine Similarity antara Kueri $Q$ dan Dokumen $D_i$**:
   $$\text{Cosine}(Q, D_i) = \frac{\sum_t W(t, Q)\cdot W(t, D_i)}{\|W_Q\|_2 \cdot \|W_{D_i}\|_2} = \sum_t \hat{W}(t, Q)\cdot \hat{W}(t, D_i)$$

## Struktur Proyek

- `pemodelan_tfidf.ipynb` — Notebook pemodelan lengkap (EDA dataset lowongan kerja Glints Indonesia, preprocessing Bahasa Indonesia, pembobotan TF-IDF & analisis efisiensi Sparse CSR, verifikasi manual sinkron Excel, uji query pencari kerja, serta ekspor artefak model `models/tfidf_recommender.joblib`).
- `app.py` — Server web Flask minimalis (`templates/index.html`, `static/style.css`, `static/app.js`) tempat pengguna mengetik keahlian atau posisi yang dicari dalam Bahasa Indonesia dan menerima rekomendasi lowongan teratas.
- `nlp_engine.py` — Modul preprocessing Bahasa Indonesia (case folding, tokenisasi, stopword removal `nltk`, stemming `PySastrawi` dengan cache), pemuatan/pembuatan matriks sparse TF-IDF dari `description`, pencocokan Cosine Similarity, dan verifikasi simulasi mini.
- `scripts/build_notebook.py` — Pembangun & pengeksekusi otomatis `pemodelan_tfidf.ipynb` serta `models/tfidf_recommender.joblib`.
- `scripts/generate_artifacts.py` — Generator otomatis untuk `simulasi_perhitungan_nlp.xlsx`, `docs/flowchart_sistem.png`, `docs/flowchart_sistem.svg`, dan `docs/FLOWCHART.md`.
- `scripts/generate_pdf_guide.py` & `Penjelasan_Detail_Kode_NLP.pdf` — Dokumentasi teknis lengkap (arsitektur, rumus matematis, bedah kode per file, penjelasan Excel, dan tanya-jawab presentasi) dalam format PDF.
- `tests/verify_all.py` — Pengujian performa engine, kesesuaian rumus Excel terhadap `scikit-learn`, kebersihan aset & status eksekusi notebook, dan uji endpoint web Flask (`test_client`).

## Cara Menjalankan

```bash
# 1. (Opsional) Bangun ulang & eksekusi notebook pemodelan + artefak model
python scripts/build_notebook.py

# 2. (Opsional) Bangun ulang file Excel simulasi & diagram flowchart
python scripts/generate_artifacts.py

# 3. Jalankan pengujian otomatis menyeluruh
python tests/verify_all.py

# 4. Jalankan aplikasi demo web (buka http://127.0.0.1:5000)
python app.py
```
