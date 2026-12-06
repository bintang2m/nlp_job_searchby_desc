# Flowchart Sistem Rekomendasi Lowongan Kerja Indonesia (TF-IDF + Cosine Similarity)

```mermaid
flowchart TD
    A(["MULAI"]) --> B[/"Input Dataset Publik Lowongan Kerja Glints Indonesia<br/>(glints_jobs_indonesia.csv : 5.000 Lowongan)"/]
    B --> C["Ekstraksi Teks Deskripsi & Kualifikasi Lowongan<br/>(Kolom description)"]
    C --> D["Text Preprocessing Korpus Bahasa Indonesia<br/>Case Folding, Tokenisasi, Stopword Removal, Stemming Sastrawi"]
    D --> E["Pembentukan Matriks Sparse TF-IDF (Unigram & Bigram)<br/>dan Normalisasi Vektor L2"]
    E --> F[/"Input Keahlian / Pengalaman / Posisi yang Dicari Pengguna<br/>(Teks Bahasa Indonesia)"/]
    F --> G["Text Preprocessing & Transformasi Query ke Vektor TF-IDF<br/>(Menggunakan Kosakata & IDF Korpus)"]
    G --> H["Perhitungan Cosine Similarity antara Vektor Query<br/>dan Seluruh Vektor Deskripsi Lowongan"]
    H --> I["Pengurutan Skor Kemiripan Menurun (Top-K)"]
    I --> J[/"Tampilkan Rekomendasi Lowongan, Perusahaan, Lokasi, & Skor (%)"/]
    J --> K(["SELESAI"])
```

## Ringkasan Alur Sistem

1. **Input Dataset**: Memuat 5.000 lowongan kerja unik berbahasa Indonesia dari `data/glints_jobs_indonesia.csv`.
2. **Ekstraksi Deskripsi**: Mengambil kolom `description` yang berisi deskripsi pekerjaan dan kualifikasi sebagai dasar pencocokan.
3. **Text Preprocessing Bahasa Indonesia**: Melakukan case folding, tokenisasi alfabet (>= 2 huruf), penghapusan stopword Bahasa Indonesia + kata template lowongan, dan stemming menggunakan Sastrawi (`PySastrawi`).
4. **Indeks TF-IDF Sparse**: Membangun matriks sparse CSR (`min_df=2`, unigram & bigram, `smooth_idf=True`, `norm='l2'`) agar komputasi ringan di CPU.
5. **Input & Transformasi Query**: Memproses profil/keahlian yang diketik pengguna melalui pipeline preprocessing identik lalu memproyeksikannya menggunakan kosakata dan IDF korpus.
6. **Cosine Similarity & Ranking**: Menghitung cosine similarity antara vektor query dan seluruh deskripsi lowongan, lalu menampilkan Top-K lowongan paling relevan beserta perusahaan, lokasi, kategori, dan skor kemiripan.
