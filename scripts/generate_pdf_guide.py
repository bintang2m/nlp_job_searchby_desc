from __future__ import annotations

from pathlib import Path
import shutil
import textwrap

import nbformat
from PIL import Image as PilImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
PDF_PATH = ROOT_DIR / "Penjelasan_Detail_Kode_NLP.pdf"
NOTEBOOK_PATH = ROOT_DIR / "pemodelan_tfidf.ipynb"
NLP_ENGINE_PATH = ROOT_DIR / "nlp_engine.py"
APP_PY_PATH = ROOT_DIR / "app.py"
FLOWCHART_PNG = ROOT_DIR / "docs" / "flowchart_sistem.png"


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cover_kicker": ParagraphStyle(
            "CoverKicker",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#2563EB"),
            spaceAfter=6,
        ),
        "cover_title": ParagraphStyle(
            "CoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=25,
            textColor=colors.HexColor("#0F172A"),
            alignment=TA_LEFT,
            spaceAfter=8,
        ),
        "cover_sub": ParagraphStyle(
            "CoverSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10.2,
            leading=14.8,
            textColor=colors.HexColor("#475569"),
            spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14.2,
            leading=18.5,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=14,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.3,
            leading=15.2,
            textColor=colors.HexColor("#1E3A8A"),
            spaceBefore=11,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "h3": ParagraphStyle(
            "H3",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=9.8,
            leading=13.5,
            textColor=colors.HexColor("#334155"),
            spaceBefore=7,
            spaceAfter=3,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.9,
            textColor=colors.HexColor("#1E293B"),
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13.5,
            textColor=colors.HexColor("#1E293B"),
            leftIndent=14,
            firstLineIndent=-9,
            spaceAfter=4,
        ),
        "callout_title": ParagraphStyle(
            "CalloutTitle",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.4,
            leading=13,
            textColor=colors.HexColor("#1E3A8A"),
            spaceAfter=3,
        ),
        "callout_body": ParagraphStyle(
            "CalloutBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.0,
            leading=13.3,
            textColor=colors.HexColor("#1E293B"),
            alignment=TA_LEFT,
        ),
        "th": ParagraphStyle(
            "TH",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.3,
            leading=11.2,
            textColor=colors.white,
            alignment=TA_LEFT,
        ),
        "td": ParagraphStyle(
            "TD",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=11.5,
            textColor=colors.HexColor("#1E293B"),
            alignment=TA_LEFT,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.3,
            leading=11.8,
            textColor=colors.HexColor("#64748B"),
            alignment=TA_CENTER,
            spaceBefore=4,
            spaceAfter=10,
        ),
        "code": ParagraphStyle(
            "Code",
            parent=base["Code"],
            fontName="Courier",
            fontSize=7.4,
            leading=10.0,
            textColor=colors.HexColor("#0F172A"),
        ),
        "out_code": ParagraphStyle(
            "OutCode",
            parent=base["Code"],
            fontName="Courier",
            fontSize=7.2,
            leading=9.6,
            textColor=colors.HexColor("#1E293B"),
        ),
    }


def _draw_page_chrome(canvas, doc) -> None:
    canvas.saveState()
    page_num = canvas.getPageNumber()
    w, h = A4
    if page_num >= 2:
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(
            doc.leftMargin,
            h - 1.25 * cm,
            "Bedah Kode Urutan Eksekusi: pemodelan_tfidf.ipynb -> nlp_engine.py -> app.py",
        )
        canvas.setStrokeColor(colors.HexColor("#E2E8F0"))
        canvas.setLineWidth(0.6)
        canvas.line(doc.leftMargin, h - 1.38 * cm, w - doc.rightMargin, h - 1.38 * cm)

    canvas.setStrokeColor(colors.HexColor("#E2E8F0"))
    canvas.setLineWidth(0.6)
    canvas.line(doc.leftMargin, 1.38 * cm, w - doc.rightMargin, 1.38 * cm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawRightString(w - doc.rightMargin, 1.0 * cm, f"Halaman {page_num}")
    canvas.drawString(
        doc.leftMargin,
        1.0 * cm,
        "e:\\desktop\\course — Sistem Rekomendasi Lowongan Kerja (Glints Indonesia)",
    )
    canvas.restoreState()


def _slice_numbered(lines: list[str], start_line: int, end_line: int) -> str:
    """Ambil potongan baris [start_line..end_line] (1-indexed) beserta nomor baris."""
    selected = []
    for idx in range(start_line - 1, min(end_line, len(lines))):
        selected.append(f"{idx + 1:03d} | {lines[idx]}")
    return "\n".join(selected)


def _extract_cell_stream_output(cell) -> str:
    parts: list[str] = []
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream":
            txt = "".join(out.get("text", []))
            if txt.strip():
                parts.append(txt.rstrip())
    return "\n".join(parts)


def build_pdf(output_path: Path = PDF_PATH) -> None:
    styles = _build_styles()
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=1.75 * cm,
        rightMargin=1.75 * cm,
        topMargin=1.95 * cm,
        bottomMargin=1.85 * cm,
        title="Penjelasan Lengkap Sistem NLP Sesuai Urutan Eksekusi",
        author="Dokumentasi Proyek NLP",
    )
    avail_w = doc.width
    story = []

    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    nb_code_cells = [c for c in nb.cells if c.cell_type == "code"]
    nlp_lines = NLP_ENGINE_PATH.read_text(encoding="utf-8").splitlines()
    app_lines = APP_PY_PATH.read_text(encoding="utf-8").splitlines()

    def h1(text: str) -> Paragraph:
        return Paragraph(text, styles["h1"])

    def h2(text: str) -> Paragraph:
        return Paragraph(text, styles["h2"])

    def h3(text: str) -> Paragraph:
        return Paragraph(text, styles["h3"])

    def body(html_text: str) -> Paragraph:
        return Paragraph(html_text, styles["body"])

    def bullet(html_text: str) -> Paragraph:
        return Paragraph(f"&bull;&nbsp;&nbsp;{html_text}", styles["bullet"])

    def callout(title: str, html_text: str, bg: str = "#EFF6FF", border: str = "#2563EB") -> Table:
        inner = [
            [Paragraph(title, styles["callout_title"])],
            [Paragraph(html_text, styles["callout_body"])],
        ]
        tbl = Table(inner, colWidths=[avail_w])
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                    ("LINEBEFORE", (0, 0), (0, -1), 3, colors.HexColor(border)),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (0, 0), 8),
                    ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
                    ("TOPPADDING", (0, 1), (-1, -1), 1),
                    ("BOTTOMPADDING", (0, 0), (0, 0), 1),
                ]
            )
        )
        return tbl

    def code_block(
        code_str: str,
        bg_hex: str = "#F1F5F9",
        border_hex: str = "#CBD5E1",
        style_key: str = "code",
        max_width_chars: int = 84,
        chunk_size: int = 22,
    ) -> Table:
        wrapped_lines: list[str] = []
        for raw_line in code_str.rstrip().splitlines():
            if len(raw_line) <= max_width_chars:
                wrapped_lines.append(raw_line)
            else:
                indent_len = len(raw_line) - len(raw_line.lstrip(" "))
                sub_indent = " " * min(indent_len + 6, 26)
                chunks = textwrap.wrap(
                    raw_line,
                    width=max_width_chars,
                    subsequent_indent=sub_indent,
                    break_long_words=True,
                    break_on_hyphens=False,
                )
                wrapped_lines.extend(chunks if chunks else [raw_line])

        if not wrapped_lines:
            wrapped_lines = [""]

        rows = []
        for i in range(0, len(wrapped_lines), chunk_size):
            part = "\n".join(wrapped_lines[i : i + chunk_size])
            rows.append([Preformatted(part, styles[style_key])])

        tbl = Table(rows, colWidths=[avail_w])
        cmds = [
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg_hex)),
            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(border_hex)),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ("TOPPADDING", (0, 0), (-1, 0), 6),
            ("BOTTOMPADDING", (0, -1), (-1, -1), 6),
        ]
        tbl.setStyle(TableStyle(cmds))
        return tbl

    def styled_table(headers: list[str], rows: list[list[str]], ratios: list[float]) -> Table:
        col_widths = [avail_w * r for r in ratios]
        data = [[Paragraph(h, styles["th"]) for h in headers]]
        for row in rows:
            data.append([Paragraph(cell, styles["td"]) for cell in row])
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        style_cmds = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
        for r_idx in range(1, len(data)):
            if r_idx % 2 == 0:
                style_cmds.append(
                    ("BACKGROUND", (0, r_idx), (-1, r_idx), colors.HexColor("#F8FAFC"))
                )
        tbl.setStyle(TableStyle(style_cmds))
        return tbl

    def add_walkthrough(items: list[tuple[str, str]]) -> None:
        for lbl, html_txt in items:
            story.append(bullet(f"<b>{lbl}:</b> {html_txt}"))
        story.append(Spacer(1, 5))

    # =========================================================================
    # PENDAHULUAN: GAMBARAN BESAR URUTAN EKSEKUSI
    # =========================================================================
    story.append(
        Paragraph("PANDUAN BEDAH KODE SESUAI URUTAN EKSEKUSI", styles["cover_kicker"])
    )
    story.append(
        Paragraph(
            "Penjelasan Rinci pemodelan_tfidf.ipynb, nlp_engine.py, dan app.py",
            styles["cover_title"],
        )
    )
    story.append(
        Paragraph(
            "Dokumen ini membedah secara lengkap setiap sel kode dan setiap fungsi (def / class / route) "
            "berdasarkan urutan eksekusinya yang nyata: mulai dari tahap training offline di Jupyter Notebook "
            "(pemodelan_tfidf.ipynb), tahap pemuatan model dan pemrosesan kueri di modul mesin NLP "
            "(nlp_engine.py), hingga tahap penyajian server web Flask (app.py) ke browser.",
            styles["cover_sub"],
        )
    )

    story.append(
        callout(
            "Urutan Eksekusi Kronologis Tiga File Inti",
            "<b>Tahap 1 — pemodelan_tfidf.ipynb (Dijalankan Offline Terlebih Dahulu):</b> "
            "Membaca 5.000 lowongan kerja dari <i>data/glints_jobs_indonesia.csv</i>, melakukan eksplorasi "
            "(EDA), membersihkan seluruh deskripsi dengan NLTK + Sastrawi (sambil menyimpan kamus cache kata ke "
            "<i>data/.stem_cache_id.json</i>), melatih <i>TfidfVectorizer</i> menjadi matriks sparse CSR "
            "<b>5.000 x 56.162</b> (<b>7,72 MB</b>), menguji pencarian, lalu mengekspor artefak "
            "model ke <b>models/tfidf_recommender.joblib</b>.<br/><br/>"
            "<b>Tahap 2 — nlp_engine.py (Di-import Saat Server Web Menyala):</b> "
            "Murni berperan sebagai mesin inferensi yang memuat <i>models/tfidf_recommender.joblib</i> "
            "dalam ~0,25 detik tanpa training ulang dari CSV, serta menyediakan fungsi "
            "<i>preprocess_query()</i> dan <i>recommend_by_query()</i> untuk mengolah kalimat ketikan user.<br/><br/>"
            "<b>Tahap 3 — app.py (Dijalankan via python app.py untuk Melayani User):</b> "
            "Menyalakan server web Flask di <i>http://127.0.0.1:5000</i>, memanggil <i>get_engine()</i> sekali saat startup, "
            "menampilkan halaman HTML (<i>GET /</i>), lalu menerima ketikan user lewat <i>POST /api/recommend</i> "
            "dan mengembalikan 6 lowongan paling mirip dalam format JSON.",
        )
    )
    story.append(Spacer(1, 10))

    story.append(h2("Ringkasan Ketentuan Tugas (tugas.txt) &amp; Artefak Pendukung"))
    story.append(
        styled_table(
            ["Komponen", "File Terkait", "Fungsi dalam Proyek"],
            [
                ["Pemodelan &amp; Training TF-IDF", "<b>pemodelan_tfidf.ipynb</b>", "Eksplorasi data, preprocessing, training TF-IDF, verifikasi manual, dan ekspor <i>models/tfidf_recommender.joblib</i>."],
                ["Mesin Inferensi &amp; Preprocessing Query", "<b>nlp_engine.py</b>", "Memuat <i>.joblib</i> ke RAM, membersihkan teks ketikan user secara real-time, menghitung Cosine Similarity &amp; kata cocok."],
                ["Server Web &amp; API Demo", "<b>app.py</b> + <i>templates/index.html</i> + <i>static/*</i>", "Menyajikan tampilan input pencari kerja di browser dan meneruskan permintaan ke <i>nlp_engine.py</i>."],
                ["Flowchart &amp; Simulasi Excel", "<b>docs/flowchart_sistem.png</b> &amp; <b>simulasi_perhitungan_nlp.xlsx</b>", "Bukti alur sistem dan perhitungan matematis Excel (100% rumus aktif, selisih maks 1,78e-15 vs scikit-learn)."],
            ],
            [0.24, 0.31, 0.45],
        )
    )

    if FLOWCHART_PNG.exists():
        story.append(Spacer(1, 10))
        with PilImage.open(FLOWCHART_PNG) as im:
            px_w, px_h = im.size
        max_w = avail_w * 0.72
        max_h = 330.0
        scale = min(max_w / px_w, max_h / px_h)
        img = Image(str(FLOWCHART_PNG), width=px_w * scale, height=px_h * scale)
        img.hAlign = "CENTER"
        story.append(img)
        story.append(
            Paragraph(
                "Gambar 1. Flowchart Sistem Rekomendasi Lowongan Kerja Indonesia (docs/flowchart_sistem.png).",
                styles["caption"],
            )
        )

    # =========================================================================
    # BAB 1: BEDAH LENGKAP PEMODELAN_TFIDF.IPYNB
    # =========================================================================
    story.append(PageBreak())
    story.append(h1("BAB 1. Bedah Lengkap pemodelan_tfidf.ipynb (Sel Kode 1 s.d. 7)"))
    story.append(
        body(
            "File <b>pemodelan_tfidf.ipynb</b> dijalankan secara berurutan dari atas ke bawah (Sel Kode 1 sampai "
            "Sel Kode 7). Tujuannya adalah memastikan modul terinstal di kernel aktif, memahami data mentah, "
            "membersihkan teks Bahasa Indonesia, melatih vektor TF-IDF, menguji pencarian, lalu menyimpan hasil "
            "latihan ke <b>models/tfidf_recommender.joblib</b>."
        )
    )

    # --- SEL 1 (INSTALASI) ---
    story.append(h2("1.1 Sel Kode 1 — Instalasi Otomatis Modul &amp; Korpus Stopword"))
    story.append(code_block(nb_code_cells[0].source))
    out_inst = _extract_cell_stream_output(nb_code_cells[0])
    if out_inst:
        story.append(Spacer(1, 3))
        story.append(code_block("OUTPUT TERCETAK DI NOTEBOOK:\n" + out_inst, bg_hex="#F8FAFC", style_key="out_code"))
    story.append(Spacer(1, 5))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Ini adalah sel pemeriksaan dan instalasi modul otomatis agar notebook dapat dijalankan di lingkungan Python mana pun tanpa error <i>No module named 'Sastrawi'</i> atau pustaka lainnya."),
            ("Kapan dieksekusi &amp; input", "Dieksekusi paling pertama (urutan ke-1) sebelum sel import pustaka."),
            ("Cara kerja bagian demi bagian", "<i>REQUIRED_PACKAGES</i> memetakan nama modul impor Python ke nama paket pip-nya (misal <i>Sastrawi -&gt; PySastrawi</i>, <i>sklearn -&gt; scikit-learn</i>). Fungsi <i>importlib.util.find_spec()</i> mengecek modul mana yang belum ada di <i>sys.executable</i> (kernel aktif). Hanya paket yang belum tersedia saja yang diinstal lewat <i>subprocess.check_call([sys.executable, \"-m\", \"pip\", \"install\", \"-q\", *missing])</i>. Setelah itu <i>nltk.data.find(\"corpora/stopwords\")</i> memastikan daftar stopword NLTK tersedia dan mengunduhnya otomatis bila belum ada."),
            ("Hasil keluaran", "Seluruh library siap dipakai dan tercetak alamat interpreter Python yang aktif."),
            ("Digunakan untuk apa selanjutnya", "Menjamin Sel Kode 2 sampai Sel Kode 7 serta <i>app.py</i> tidak gagal akibat modul hilang."),
        ]
    )

    # --- SEL 2 ---
    story.append(h2("1.2 Sel Kode 2 — Import Pustaka &amp; Memuat Dataset"))
    story.append(code_block(nb_code_cells[1].source))
    out0 = _extract_cell_stream_output(nb_code_cells[1])
    if out0:
        story.append(Spacer(1, 3))
        story.append(code_block("OUTPUT TERCETAK DI NOTEBOOK:\n" + out0, bg_hex="#F8FAFC", style_key="out_code"))
    story.append(Spacer(1, 5))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Ini adalah sel inisialisasi dan pembacaan dataset awal untuk menyiapkan seluruh library Python serta memuat 5.000 data lowongan kerja ke dalam tabel DataFrame pandas."),
            ("Kapan dieksekusi &amp; input", "Dieksekusi urutan ke-2 di notebook. Input utamanya adalah berkas CSV <i>data/glints_jobs_indonesia.csv</i>."),
            ("Cara kerja bagian demi bagian", "Baris impor memuat <i>json, Path, re, time</i> (utilitas standar), <i>joblib</i> (menyimpan model), <i>matplotlib, numpy, pandas</i> (grafik &amp; olah tabel), <i>StemmerFactory</i> dari PySastrawi (stemming Bahasa Indonesia), serta <i>TfidfVectorizer</i> dan <i>cosine_similarity</i> dari scikit-learn. Selanjutnya <i>pd.read_csv(DATA_PATH).fillna(\"\")</i> membaca file CSV dan mengganti seluruh sel kosong (NaN, misalnya di kolom <i>salary_range</i>) menjadi string kosong agar tidak memicu error teks. Lalu <i>df.shape</i> mencetak dimensi, <i>df['category'].nunique()</i> menghitung jumlah kategori unik, <i>value_counts().head(10)</i> mengambil 10 kategori terbanyak, dan <i>display(df[...].head(5))</i> menampilkan 5 baris sampel."),
            ("Hasil keluaran", "Terbentuk variabel DataFrame <i>df</i> berukuran <b>5.000 baris x 9 kolom</b>, informasi 10 kategori terbanyak, dan preview 5 baris pertama lowongan."),
            ("Digunakan untuk apa selanjutnya", "Variabel <i>df</i> dan seluruh library yang di-import di sini dipakai oleh Sel Kode 3 sampai Sel Kode 7."),
        ]
    )

    # --- SEL 3 ---
    story.append(h2("1.3 Sel Kode 3 — Visualisasi Eksplorasi Data (EDA)"))
    story.append(code_block(nb_code_cells[2].source))
    story.append(Spacer(1, 5))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Ini adalah sel visualisasi EDA (<i>Exploratory Data Analysis</i>) untuk menggambar dua grafik karakteristik dataset secara berdampingan."),
            ("Kapan dieksekusi &amp; input", "Dieksekusi urutan ke-3 setelah <i>df</i> termuat, dengan input kolom <i>df[\"category\"]</i> dan <i>df[\"description\"]</i>."),
            ("Cara kerja bagian demi bagian", "<i>%matplotlib inline</i> memastikan gambar grafik tertanam langsung di notebook. <i>plt.subplots(1, 2, figsize=(12.5, 4.4))</i> membuat kanvas berisi 1 baris dan 2 kolom grafik. Grafik kiri (<i>axes[0]</i>) mengambil 10 kategori terbanyak lalu membalik urutannya memakai slice <i>[::-1]</i> agar kategori terbesar berada di posisi paling atas pada grafik batang horizontal <i>barh()</i>, lalu memberi label angka di ujung batang dengan <i>axes[0].text()</i>. Grafik kanan (<i>axes[1]</i>) menghitung panjang karakter tiap deskripsi lewat <i>df[\"description\"].str.len()</i>, menggambar histogram 25 bin, dan menambahkan garis vertikal putus-putus merah/biru (<i>axvline</i>) untuk menandai nilai rata-rata panjang karakter."),
            ("Hasil keluaran", "Dua grafik terpasang di notebook: diagram batang 10 kategori lowongan terbanyak dan histogram sebaran panjang karakter deskripsi pekerjaan."),
            ("Digunakan untuk apa selanjutnya", "Sebagai bukti analisis awal bahwa panjang deskripsi tiap iklan sangat bervariasi—inilah alasan kuat mengapa model nantinya wajib memakai normalisasi vektor <b>L2</b>."),
        ]
    )

    # --- SEL 4 ---
    story.append(h2("1.4 Sel Kode 4 — Stopwords, Fungsi Stemming Ber-Cache, &amp; Preprocessing 5.000 Deskripsi"))
    story.append(code_block(nb_code_cells[3].source))
    out2 = _extract_cell_stream_output(nb_code_cells[3])
    if out2:
        story.append(Spacer(1, 3))
        story.append(code_block("OUTPUT TERCETAK DI NOTEBOOK:\n" + out2, bg_hex="#F8FAFC", style_key="out_code"))
    story.append(Spacer(1, 5))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Sel ini mendefinisikan seluruh aturan pembersihan teks Bahasa Indonesia (<i>stem_word</i>, <i>preprocess_detailed</i>, <i>preprocess_text</i>) dan langsung membersihkan 5.000 deskripsi lowongan."),
            ("Kapan dieksekusi &amp; input", "Dieksekusi urutan ke-4. Inputnya adalah kolom mentah <i>df[\"description\"]</i> serta kamus cache lama <i>data/.stem_cache_id.json</i> (jika sudah ada)."),
            ("Cara kerja bagian demi bagian", "Pertama, blok <i>try-except</i> memuat 758 kata stopword Bahasa Indonesia dari NLTK (atau cadangan kata umum jika offline), lalu menggabungkannya dengan 11 kata template portal lowongan ke dalam <i>CATALOG_STOPWORDS</i>. Kedua, <i>STEM_CACHE</i> dimuat dari file JSON; fungsi <b>def stem_word(word)</b> mengecek apakah kata sudah ada di <i>STEM_CACHE</i> (jika ada langsung dikembalikan seketika; jika belum, diproses <i>STEMMER.stem(word)</i> lalu disimpan ke cache). Ketiga, <b>def preprocess_detailed(text, use_catalog_stopwords)</b> menjalankan 4 tahap berurutan: (1) mengubah ke huruf kecil (<i>text.lower()</i>), (2) mengambil token huruf minimal 2 karakter dengan regex <i>[a-z]{2,}</i>, (3) memisahkan token yang masuk <i>stop_set</i> ke <i>removed_stopwords</i> dan sisanya ke <i>filtered_tokens</i>, (4) melakukan stemming dengan loop <i>for</i> biasa dan hanya meloloskan kata dasar dengan panjang <i>&gt;= 2</i>. Keempat, <b>def preprocess_text(...)</b> membungkus fungsi detail dan langsung mengambil string akhir <i>final_text</i>. Terakhir, sel ini mencetak contoh tahapan pada <i>df.iloc[0]</i>, memproses semua 5.000 deskripsi ke kolom baru <i>df[\"clean_description\"]</i>, dan menyimpan penambahan kata ke <i>data/.stem_cache_id.json</i>."),
            ("Hasil keluaran", "Kolom baru <i>df[\"clean_description\"]</i> berisi kata-kata dasar bersih siap hitung, file cache <i>data/.stem_cache_id.json</i> diperbarui, dan preview 5 baris awal ditampilkan."),
            ("Digunakan untuk apa selanjutnya", "Kolom <i>df[\"clean_description\"]</i> menjadi input langsung untuk pelatihan matriks TF-IDF di Sel Kode 5."),
        ]
    )

    # --- SEL 5 ---
    story.append(h2("1.5 Sel Kode 5 — Pelatihan TfidfVectorizer &amp; Efisiensi Memori Sparse CSR"))
    story.append(code_block(nb_code_cells[4].source))
    out3 = _extract_cell_stream_output(nb_code_cells[4])
    if out3:
        story.append(Spacer(1, 3))
        story.append(code_block("OUTPUT TERCETAK DI NOTEBOOK:\n" + out3, bg_hex="#F8FAFC", style_key="out_code"))
    story.append(Spacer(1, 5))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Sel ini melatih model <b>TfidfVectorizer</b> pada seluruh 5.000 deskripsi bersih, membangun matriks vektor TF-IDF, dan menghitung penghematan memori Sparse CSR dibanding Dense."),
            ("Kapan dieksekusi &amp; input", "Dieksekusi urutan ke-5 dengan input <i>df[\"clean_description\"]</i>."),
            ("Cara kerja bagian demi bagian", "Objek <i>TfidfVectorizer</i> dikonfigurasi dengan <i>min_df=2</i> (abaikan kata yang cuma muncul di 1 iklan), <i>ngram_range=(1, 2)</i> (ambil 1 kata dan pasangan 2 kata), <i>smooth_idf=True</i> (pakai rumus <i>ln((1+N)/(1+DF))+1</i>), <i>norm=\"l2\"</i> (panjang vektor tiap iklan disamakan = 1), <i>sublinear_tf=False</i> (TF dihitung linier), dan <i>token_pattern=r\"(?u)\\b[a-z]{2,}\\b\"</i>. Saat <i>vectorizer.fit_transform(...)</i> dipanggil, scikit-learn menyusun kamus kata, menghitung nilai IDF seluruh term, dan mengembalikan matriks <i>tfidf_matrix</i> berformat Compressed Sparse Row (CSR). Kemudian kode menghitung jumlah byte riil CSR (<i>data.nbytes + indices.nbytes + indptr.nbytes</i>) dan membandingkannya dengan ukuran matriks padat 64-bit (<i>num_docs * vocab_size * 8</i> byte), lalu menyimpannya ke dictionary <i>stats</i> dan menampilkan 10 kata dengan IDF terendah serta 10 bigram teratas."),
            ("Hasil keluaran", "Terbentuk objek <i>vectorizer</i> terlatih, matriks <i>tfidf_matrix</i> berdimensi <b>5.000 x 56.162</b> (memori <b>7,72 MB</b>, hemat <b>99,64%</b> dari ~2,14 GB Dense), array <i>feature_names</i>, <i>idf_values</i>, dan kamus <i>stats</i>."),
            ("Digunakan untuk apa selanjutnya", "<i>vectorizer</i> dan <i>tfidf_matrix</i> dipakai pada Sel Kode 6 untuk uji coba pencarian dan disimpan ke <i>.joblib</i> pada Sel Kode 7."),
        ]
    )

    # --- SEL 6 ---
    story.append(h2("1.6 Sel Kode 6 — Fungsi cari_lowongan() &amp; Uji Coba 3 Skenario User"))
    story.append(code_block(nb_code_cells[5].source))
    story.append(Spacer(1, 5))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Sel ini mendefinisikan fungsi <b>def cari_lowongan(query, top_k=5)</b> untuk menguji langsung kinerja model terhadap 3 contoh kalimat pencarian pencari kerja."),
            ("Kapan dieksekusi &amp; input", "Dieksekusi urutan ke-6 dengan input string teks bebas (<i>query</i>) dan jumlah hasil maksimal (<i>top_k</i>)."),
            ("Cara kerja bagian demi bagian", "Pertama, <i>preprocess_text(query)</i> membersihkan kalimat input user agar berformat kata dasar sama seperti korpus. Kedua, <i>vectorizer.transform([cleaned])</i> mengubahnya menjadi 1 vektor TF-IDF berdimensi <i>1 x 56.162</i>. Jika kosong atau <i>q_vec.nnz == 0</i> (tidak ada kata dikenal), kembalikan tabel kosong. Ketiga, <i>cosine_similarity(q_vec, tfidf_matrix).flatten()</i> menghitung skor kemiripan antara input user dan semua 5.000 lowongan sekaligus menjadi array 1D berisi 5.000 angka. Keempat, <i>np.argsort(sims)[::-1]</i> mengurutkan indeks dari skor tertinggi ke terendah dan mengambil hingga <i>top_k</i> hasil dengan skor <i>&gt; 0.0</i>. Kelima, <i>q_vec.multiply(tfidf_matrix[int(idx)]).toarray().flatten()</i> mengalikan bobot kata query &amp; lowongan menjadi array kontribusi biasa, lalu loop <i>for</i> mengambil hingga 4 kata dengan kontribusi positif terbesar sebagai <i>Kata Kunci Cocok</i>."),
            ("Hasil keluaran", "Tiga tabel hasil rekomendasi Top-5 untuk query Admin/Excel, Perawat/STR, dan Editor Video."),
            ("Digunakan untuk apa selanjutnya", "Menjadi uji kualitas model sebelum model diekspor permanen pada Sel Kode 7."),
        ]
    )

    # --- SEL 7 ---
    story.append(h2("1.7 Sel Kode 7 — Ekspor Model ke models/tfidf_recommender.joblib"))
    story.append(code_block(nb_code_cells[6].source))
    out5 = _extract_cell_stream_output(nb_code_cells[6])
    if out5:
        story.append(Spacer(1, 3))
        story.append(code_block("OUTPUT TERCETAK DI NOTEBOOK:\n" + out5, bg_hex="#F8FAFC", style_key="out_code"))
    story.append(Spacer(1, 5))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Sel terakhir di notebook ini berfungsi membungkus seluruh objek model hasil latihan dan menyimpannya ke hard disk dalam format terkompresi <i>.joblib</i>."),
            ("Kapan dieksekusi &amp; input", "Dieksekusi paling akhir (urutan ke-7) di notebook setelah semua variabel (<i>df, vectorizer, tfidf_matrix, stats</i>) selesai dibuat."),
            ("Cara kerja bagian demi bagian", "<i>MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)</i> memastikan folder <i>models/</i> tersedia. Lalu variabel <i>bundle</i> menyatukan 4 objek penting: (1) <i>catalog_records</i> berisi 5.000 dict metadata &amp; deskripsi lowongan (format primitif Python agar kompatibel lintas versi pandas), (2) <i>vectorizer</i> berisi kamus 56.162 term + bobot IDF, (3) <i>tfidf_matrix</i> berisi matriks CSR 5.000 lowongan, dan (4) <i>stats</i> berisi metrik memori &amp; dimensi. Fungsi <i>joblib.dump(bundle, MODEL_PATH, compress=3)</i> menulis kamus Python tersebut menjadi satu file biner ringkas."),
            ("Hasil keluaran", "Terciptanya berkas <b>models/tfidf_recommender.joblib</b> di disk serta tercetak lokasi absolut dan ukuran file-nya."),
            ("Digunakan untuk apa selanjutnya", "Berkas <i>.joblib</i> inilah yang langsung dibaca oleh <b>nlp_engine.py</b> (Tahap 2) saat server web <b>app.py</b> (Tahap 3) dijalankan."),
        ]
    )

    # =========================================================================
    # BAB 2: BEDAH LENGKAP NLP_ENGINE.PY
    # =========================================================================
    story.append(PageBreak())
    story.append(h1("BAB 2. Bedah Lengkap nlp_engine.py (Baris 1 s.d. 171)"))
    story.append(
        body(
            "Ketika aplikasi web dijalankan, Flask tidak mengeksekusi file <i>.ipynb</i> dan tidak melatih ulang model dari CSV. "
            "Sebagai gantinya, <b>app.py</b> meng-import <b>nlp_engine.py</b> sebagai mesin inferensi yang ringkas dan mudah dibaca. "
            "Berikut bedah lengkap seluruh blok kode dan fungsi di <i>nlp_engine.py</i>."
        )
    )

    # --- 2.1 Imports ---
    story.append(h2("2.1 Impor Pustaka &amp; Persiapan Modul (Baris 001–012)"))
    story.append(code_block(_slice_numbered(nlp_lines, 1, 12)))
    story.append(Spacer(1, 4))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Bagian header modul yang mengimpor pustaka standar Python dan library NLP/numerik untuk inferensi."),
            ("Cara kerja bagian demi bagian", "Baris 3 mengimpor <i>lru_cache</i> untuk cache stemming di memori. Baris 4–7 mengimpor <i>Path, re, time, Any</i>. Baris 9–12 mengimpor <i>joblib</i> (pemuat <i>.joblib</i>), <i>numpy</i> (pengurutan skor), <i>StemmerFactory</i> (stemmer Bahasa Indonesia Sastrawi), dan <i>cosine_similarity</i>."),
            ("Digunakan untuk apa selanjutnya", "Menjadi fondasi seluruh fungsi dan kelas di baris 15 hingga 171."),
        ]
    )

    # --- 2.2 Stopwords ---
    story.append(h2("2.2 Stopwords &amp; def _load_stopwords() (Baris 014–051)"))
    story.append(code_block(_slice_numbered(nlp_lines, 14, 51)))
    story.append(Spacer(1, 4))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Menyiapkan daftar kata umum (<i>stopword</i>) Bahasa Indonesia dari NLTK digabung dengan 11 kata template iklan lowongan."),
            ("Kapan dieksekusi &amp; input", "Berjalan otomatis 1 kali saat modul pertama kali di-import."),
            ("Cara kerja bagian demi bagian", "Baris 15–27 mendefinisikan <i>LOWONGAN_STOPWORDS</i>. Baris 30–48: fungsi <b>def _load_stopwords()</b> mencoba mengambil 758 kata stopword Indonesia dari <i>nltk.corpus.stopwords</i> (atau memakai daftar cadangan singkat bila gagal), lalu menggabungkannya dengan <i>LOWONGAN_STOPWORDS</i> menggunakan operator <i>|</i> dan menyimpannya ke konstanta <i>STOPWORDS</i> (baris 51)."),
            ("Hasil keluaran", "Konstanta himpunan <i>STOPWORDS</i> siap pakai."),
            ("Digunakan untuk apa selanjutnya", "Dipakai oleh <i>preprocess_query()</i> untuk membuang kata tidak penting pada ketikan user."),
        ]
    )

    # --- 2.3 Regex, Stemmer, Model Path & stem_word ---
    story.append(h2("2.3 Pola Regex, Stemmer Sastrawi, &amp; def stem_word() (Baris 052–060)"))
    story.append(code_block(_slice_numbered(nlp_lines, 52, 60)))
    story.append(Spacer(1, 4))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Menyiapkan regex huruf alfabet, objek stemmer Sastrawi, lokasi file model default, serta fungsi <b>stem_word()</b> ber-cache di RAM."),
            ("Kapan dieksekusi &amp; input", "Konstanta baris 52–54 dibuat saat import; <i>stem_word(word)</i> dipanggil tiap memproses kata input user."),
            ("Cara kerja bagian demi bagian", "Baris 52–54 mendefinisikan <i>TOKEN_PATTERN</i> (huruf a-z minimal 2 karakter), objek <i>STEMMER</i> Sastrawi, dan path default <i>models/tfidf_recommender.joblib</i>. Baris 57–60 memakai dekorator bawaan Python <i>@lru_cache(maxsize=2048)</i> pada <b>def stem_word(word)</b> sehingga kata yang pernah di-stem langsung diingat di RAM tanpa membaca file JSON terpisah."),
            ("Hasil keluaran", "String kata dasar (misal <i>\"mengelola\"</i> -&gt; <i>\"kelola\"</i>)."),
            ("Digunakan untuk apa selanjutnya", "Dipanggil oleh <i>preprocess_query()</i>."),
        ]
    )

    # --- 2.4 preprocess_query ---
    story.append(h2("2.4 def preprocess_query() (Baris 063–076)"))
    story.append(code_block(_slice_numbered(nlp_lines, 63, 76)))
    story.append(Spacer(1, 4))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Fungsi pembersih ketikan kueri pengguna dengan alur <i>for</i> loop yang sederhana dan mudah dibaca."),
            ("Kapan dieksekusi &amp; input", "Dipanggil oleh <i>recommend_by_query()</i> (baris 149) setiap kali user melakukan pencarian di web."),
            ("Cara kerja bagian demi bagian", "Baris 65–66 mengembalikan string kosong jika input kosong. Baris 68 mengubah teks jadi huruf kecil lalu memecahnya menjadi daftar kata via <i>TOKEN_PATTERN.findall(...)</i>. Baris 70–75 mengulang tiap kata: jika masuk <i>STOPWORDS</i> dilewati (<i>continue</i>); sisanya dicari kata dasarnya lewat <i>stem_word(token)</i> dan dimasukkan ke <i>hasil_stem</i> jika panjangnya minimal 2 huruf. Baris 76 menggabungkan hasilnya dipisah spasi."),
            ("Hasil keluaran", "String bersih berisi kata-kata dasar siap transformasi TF-IDF."),
            ("Digunakan untuk apa selanjutnya", "Langsung diubah menjadi vektor TF-IDF di <i>recommend_by_query()</i>."),
        ]
    )

    # --- 2.5 Class __init__ ---
    story.append(h2("2.5 Class IndonesianJobRecommender &amp; def __init__() (Baris 079–101)"))
    story.append(code_block(_slice_numbered(nlp_lines, 79, 101)))
    story.append(Spacer(1, 4))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Konstruktor kelas utama mesin inferensi yang langsung memuat artefak model terlatih dari berkas <i>models/tfidf_recommender.joblib</i>."),
            ("Kapan dieksekusi &amp; input", "Dieksekusi tepat saat <i>IndonesianJobRecommender(MODEL_PATH)</i> dipanggil oleh <i>app.py</i> ketika server dinyalakan."),
            ("Cara kerja bagian demi bagian", "Baris 84–88 mengecek keberadaan <i>self.model_path</i>; jika belum ada, langsung memunculkan <i>FileNotFoundError</i>. Baris 90–101 memuat bundel model memakai <i>joblib.load()</i> lalu memulihkan <i>self.records</i> (5.000 rekaman lowongan), <i>self.vectorizer</i>, <i>self.tfidf_matrix</i>, <i>self.feature_names</i>, dan <i>self.stats</i> ke RAM."),
            ("Hasil keluaran", "Objek mesin rekomendasi siap melayani pencarian dalam ~0,2–0,4 detik."),
            ("Digunakan untuk apa selanjutnya", "Dipakai oleh method <i>recommend_by_query()</i>."),
        ]
    )

    # --- 2.6 _top_contributing_terms ---
    story.append(h2("2.6 def _top_contributing_terms() (Baris 103–119)"))
    story.append(code_block(_slice_numbered(nlp_lines, 103, 119)))
    story.append(Spacer(1, 4))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Fungsi pembantu internal untuk mencari kata kunci yang paling berkontribusi terhadap skor kecocokan suatu lowongan."),
            ("Kapan dieksekusi &amp; input", "Dipanggil oleh <i>recommend_by_query()</i> (baris 163) untuk setiap lowongan Top-K terpilih."),
            ("Cara kerja bagian demi bagian", "Baris 107 mengalikan bobot kata query dan lowongan lalu meratakannya menjadi array biasa <i>kontribusi</i> lewat <i>.toarray().flatten()</i>. Baris 109–118 meloop indeks kontribusi terbesar (maksimal 5 kata), berhenti jika nilainya &lt;= 0, lalu menyusun daftar kamus <i>feature</i> dan <i>contribution</i>."),
            ("Hasil keluaran", "Daftar dictionary seperti <i>[{\"feature\": \"excel\", \"contribution\": 0.1421}, ...]</i>."),
            ("Digunakan untuk apa selanjutnya", "Ditampilkan di frontend sebagai lencana <b>Kata cocok</b> pada kartu lowongan."),
        ]
    )

    # --- 2.7 _row_to_item ---
    story.append(h2("2.7 def _row_to_item() (Baris 121–141)"))
    story.append(code_block(_slice_numbered(nlp_lines, 121, 141)))
    story.append(Spacer(1, 4))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Fungsi pemformat yang mengubah satu rekaman lowongan dari <i>self.records[idx]</i> menjadi dictionary siap kirim JSON."),
            ("Kapan dieksekusi &amp; input", "Dipanggil oleh <i>recommend_by_query()</i> (baris 166) untuk tiap indeks hasil pemeringkatan."),
            ("Cara kerja bagian demi bagian", "Baris 125–126 mengambil data baris ke-<i>idx</i> dan mengganti gaji kosong dengan teks <i>\"Tidak dicantumkan\"</i>. Baris 127–141 memetakan semua atribut lowongan sekaligus menghitung persentase kecocokan <i>score_pct</i>."),
            ("Hasil keluaran", "Satu dictionary berisi 13 kunci siap kirim ke browser."),
            ("Digunakan untuk apa selanjutnya", "Dikumpulkan ke list <i>results</i> dan dikembalikan sebagai respons JSON oleh <i>app.py</i>."),
        ]
    )

    # --- 2.8 recommend_by_query ---
    story.append(h2("2.8 def recommend_by_query() (Baris 143–171)"))
    story.append(code_block(_slice_numbered(nlp_lines, 143, 171)))
    story.append(Spacer(1, 4))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Fungsi utama pencarian real-time: membersihkan ketikan user, menghitung Cosine Similarity ke 5.000 lowongan, dan mengembalikan maksimal 6 hasil teratas."),
            ("Kapan dieksekusi &amp; input", "Dipanggil langsung oleh endpoint <i>POST /api/recommend</i> di <i>app.py</i> (baris 30)."),
            ("Cara kerja bagian demi bagian", "Baris 146–147 membersihkan ketikan user via <i>preprocess_query(query)</i> lalu memproyeksikannya lewat <i>self.vectorizer.transform([cleaned_query])</i>. Baris 149–153 langsung mengembalikan <i>results: []</i> jika query kosong atau tidak ada kata yang dikenal (<i>q_vec.nnz == 0</i>). Baris 155–156 menghitung 5.000 nilai Cosine Similarity lalu mengurutkan indeks skor dari terbesar ke terkecil via <i>np.argsort(sims)[::-1]</i>. Baris 158–166 mengambil maksimal <i>top_k</i> lowongan dengan <i>score &gt; 0.0</i> dan melengkapinya dengan <i>_top_contributing_terms()</i> serta <i>_row_to_item()</i>."),
            ("Hasil keluaran", "Dictionary berisi daftar maksimal 6 lowongan terurut beserta <i>latency_ms</i>."),
            ("Digunakan untuk apa selanjutnya", "Nilai <i>out[\"results\"]</i> diambil oleh <i>app.py</i> dan dikirim ke browser."),
        ]
    )

    # =========================================================================
    # BAB 3: BEDAH LENGKAP APP.PY & ALUR WEB
    # =========================================================================
    story.append(PageBreak())
    story.append(h1("BAB 3. Bedah Lengkap app.py (Baris 1 s.d. 36) &amp; Interaksi Browser"))
    story.append(
        body(
            "File <b>app.py</b> adalah jembatan paling tipis dan cepat antara browser pengguna dan <b>nlp_engine.py</b>. "
            "Meskipun hanya 36 baris, setiap barisnya memegang peran penting dalam urutan eksekusi server web."
        )
    )

    story.append(h2("Kode Utuh app.py (Baris 001–036)"))
    story.append(code_block(_slice_numbered(app_lines, 1, 36)))
    story.append(Spacer(1, 6))

    story.append(h2("3.1 Inisialisasi Aplikasi Flask (Baris 001–013)"))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Mengimpor framework web Flask dan mengonfigurasi lokasi file dataset serta folder aset HTML/CSS/JS."),
            ("Cara kerja bagian demi bagian", "Baris 3–6 mengimpor <i>lru_cache</i> (penyimpan cache hasil fungsi di RAM), <i>Path</i>, dan 4 komponen Flask: <i>Flask</i> (pembuat server), <i>jsonify</i> (pengubah dict Python menjadi respons JSON), <i>render_template</i> (pembaca file HTML di folder <i>templates/</i>), serta <i>request</i> (pembaca data kiriman browser). Baris 8 mengimpor <i>IndonesianJobRecommender</i> dari <i>nlp_engine.py</i>. Baris 10–11 menentukan path folder proyek dan lokasi berkas model <i>models/tfidf_recommender.joblib</i>. Baris 13 menginstansiasi objek <i>app = Flask(...)</i> dengan folder tampilan <i>templates</i> dan folder CSS/JS <i>static</i>."),
            ("Digunakan untuk apa selanjutnya", "Variabel <i>app</i> menjadi tempat menempelkan rute URL (<i>@app.route</i>) pada baris 21 dan 26."),
        ]
    )

    story.append(h2("3.2 Startup Server — Blok if __name__ == \"__main__\" (Baris 034–036) &amp; def get_engine() (Baris 016–018)"))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Bagian inilah yang pertama kali dieksekusi saat Anda menjalankan perintah <b>python app.py</b> di terminal."),
            ("Kapan dieksekusi &amp; input", "Berjalan tepat saat server dinyalakan; <i>get_engine()</i> tidak memerlukan argumen dari user."),
            ("Cara kerja bagian demi bagian", "Pertama, baris 35 langsung memanggil <b>get_engine()</b> sebagai <i>warm-up</i> sebelum server menerima traffic. Di baris 16–18, dekorator <i>@lru_cache(maxsize=1)</i> membungkus <b>def get_engine()</b>: pada panggilan pertama kali ini, ia membuat objek <i>IndonesianJobRecommender(MODEL_PATH)</i>—yang memuat <i>models/tfidf_recommender.joblib</i> ke RAM (~0,25 detik)—lalu menyimpan objek tersebut di cache memori. Pada ratusan atau ribuan panggilan berikutnya nanti, Python tidak membuat objek baru lagi, melainkan langsung mengembalikan objek yang sudah ada di RAM. Setelah model siap di memori, baris 36 menjalankan <i>app.run(host=\"127.0.0.1\", port=5000, debug=False)</i>. Parameter <i>debug=False</i> sengaja dipakai agar server tidak melakukan reload ganda yang dapat memuat model dua kali ke RAM."),
            ("Hasil keluaran", "Server web lokal aktif di alamat <i>http://127.0.0.1:5000</i> dengan matriks TF-IDF 5.000 lowongan sudah standby di RAM."),
            ("Digunakan untuk apa selanjutnya", "Menunggu permintaan HTTP dari browser user melalui dua rute: <i>/</i> dan <i>/api/recommend</i>."),
        ]
    )

    story.append(h2("3.3 Rute Halaman Utama — @app.route(\"/\") &amp; def index() (Baris 021–023)"))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Fungsi handler untuk alamat root <b>http://127.0.0.1:5000/</b> yang mengirimkan antarmuka web ke browser user."),
            ("Kapan dieksekusi &amp; input", "Berjalan otomatis ketika user membuka atau me-refresh URL utama di browser (metode HTTP <i>GET</i>)."),
            ("Cara kerja bagian demi bagian", "Flask mencocokkan permintaan <i>GET /</i> ke fungsi <b>def index()</b>, lalu memanggil <i>render_template(\"index.html\")</i> yang membaca berkas <i>templates/index.html</i> dan mengirimkannya ke browser. Browser kemudian otomatis mengunduh <i>static/style.css</i> dan <i>static/app.js</i>."),
            ("Hasil keluaran", "Halaman web <i>\"Cari pekerjaan berdasarkan keahlian atau deskripsi\"</i> tampil bersih di browser beserta kotak input pencarian."),
            ("Digunakan untuk apa selanjutnya", "User kini siap mengetik keahlian atau posisi pekerjaan yang diinginkan."),
        ]
    )

    story.append(h2("3.4 Rute API Pencarian — @app.route(\"/api/recommend\", methods=[\"POST\"]) &amp; def api_recommend() (Baris 026–031)"))
    add_walkthrough(
        [
            ("Apa ini &amp; fungsinya", "Endpoint API yang menjadi titik temu antara ketikan user di browser dan mesin NLP di Python."),
            ("Kapan dieksekusi &amp; input", "Berjalan setiap kali user menekan tombol <b>Cari</b> atau menekan Enter di <i>templates/index.html</i>. Input dikirim oleh fungsi JavaScript <i>searchJobs()</i> (di <i>static/app.js</i> baris 76–108) melalui <i>fetch(\"/api/recommend\", { method: \"POST\", body: JSON.stringify({ query }) })</i>."),
            ("Cara kerja bagian demi bagian", "Baris 28 membaca muatan JSON kiriman browser dengan <i>request.get_json(silent=True) or {}</i> (aman apabila body kosong/rusak). Baris 29 mengambil nilai kunci <i>\"query\"</i>, mengubahnya ke string, dan membuang spasi berlebih dengan <i>.strip()</i>. Baris 30 memanggil <i>get_engine()</i> (mengambil instan dari cache RAM dalam 0 ms) lalu memanggil <i>.recommend_by_query(query=query, top_k=6)</i> di <i>nlp_engine.py</i>—yang membersihkan input user dengan <i>preprocess_query()</i>, mengubahnya menjadi vektor TF-IDF, menghitung Cosine Similarity ke 5.000 lowongan, dan mengambil 6 hasil teratas. Baris 31 membungkus <i>out[\"results\"]</i> menggunakan <i>jsonify(...)</i> dan mengirimkannya kembali sebagai respons HTTP 200 JSON ke browser."),
            ("Hasil keluaran", "Respons JSON berisi array <i>\"results\"</i> (maksimal 6 lowongan lengkap dengan <i>title, company, location, salary_range, category, description, score_pct,</i> dan <i>shared_terms</i>)."),
            ("Digunakan untuk apa selanjutnya", "Di sisi browser, fungsi <i>renderResults(items)</i> pada <i>static/app.js</i> (baris 27–74) membaca JSON tersebut, melindungi teks dari XSS via <i>escapeHtml()</i>, dan merender 6 daftar lowongan beserta skor kecocokan serta kata cocok langsung ke layar tanpa reload halaman."),
        ]
    )

    story.append(h2("3.5 Ringkasan Urutan Eksekusi Lengkap (Langkah 1 s.d. 12)"))
    story.append(
        styled_table(
            ["Urutan", "Lokasi File &amp; Fungsi", "Aksi yang Terjadi"],
            [
                ["1", "<i>pemodelan_tfidf.ipynb</i> (Sel 1–2)", "Memuat 5.000 lowongan Glints Indonesia dan memvisualisasikan distribusi kategori serta panjang deskripsi."],
                ["2", "<i>pemodelan_tfidf.ipynb</i> (Sel 3)", "Menjalankan <i>preprocess_text()</i> (case folding, tokenisasi, stopword NLTK+katalog, stemmer Sastrawi) &amp; menyimpan <i>data/.stem_cache_id.json</i>."],
                ["3", "<i>pemodelan_tfidf.ipynb</i> (Sel 4–5)", "Melatih <i>TfidfVectorizer</i> (5.000 x 56.162, 7,72 MB CSR) dan menguji 3 query pencari kerja."],
                ["4", "<i>pemodelan_tfidf.ipynb</i> (Sel 7)", "Menyimpan <i>catalog_records, vectorizer, tfidf_matrix, stats</i> ke berkas <b>models/tfidf_recommender.joblib</b>."],
                ["5", "<i>app.py</i> (Baris 34–36)", "User menjalankan <i>python app.py</i> -&gt; memanggil <i>get_engine()</i> saat startup."],
                ["6", "<i>nlp_engine.py</i> (Baris 082–101)", "<i>IndonesianJobRecommender.__init__()</i> langsung memuat berkas <i>models/tfidf_recommender.joblib</i> ke RAM (~0,25 detik)."],
                ["7", "<i>app.py</i> (Baris 21–23)", "User membuka <i>http://127.0.0.1:5000</i> -&gt; <i>index()</i> mengirimkan <i>index.html, style.css, app.js</i>."],
                ["8", "<i>static/app.js</i> (Baris 76–94)", "User mengetik keahlian dan klik <b>Cari</b> -&gt; JavaScript mengirim JSON via <i>POST /api/recommend</i>."],
                ["9", "<i>app.py</i> (Baris 26–31)", "<i>api_recommend()</i> mengekstrak string <i>query</i> lalu memanggil <i>get_engine().recommend_by_query(query, top_k=6)</i>."],
                ["10", "<i>nlp_engine.py</i> (Baris 063–076 &amp; 146–147)", "<i>preprocess_query()</i> membersihkan &amp; men-stem ketikan user menjadi kata dasar, lalu <i>vectorizer.transform()</i> mengubahnya jadi vektor 1 x 56.162."],
                ["11", "<i>nlp_engine.py</i> (Baris 103–171)", "<i>cosine_similarity()</i> mencocokkan vektor user ke 5.000 lowongan, mengambil Top-6 skor &gt; 0, dan mengekstrak kata cocok via <i>_top_contributing_terms()</i>."],
                ["12", "<i>static/app.js</i> (Baris 27–74)", "Browser menerima JSON dan merender 6 daftar lowongan (posisi, perusahaan, lokasi, gaji, skor %, deskripsi, kata cocok) ke layar."],
            ],
            [0.11, 0.34, 0.55],
        )
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.build(story, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)
    try:
        shutil.copyfile(output_path, ROOT_DIR / "Penjelasan_Lengkap_Sistem_NLP.pdf")
    except PermissionError:
        pass
    print(f"Generated PDF guide: {output_path}")


if __name__ == "__main__":
    build_pdf()
