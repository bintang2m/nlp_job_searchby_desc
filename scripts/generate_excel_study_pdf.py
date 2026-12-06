from __future__ import annotations

import io
import math
from pathlib import Path
import zipfile

import openpyxl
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
EXCEL_PATH = ROOT_DIR / "perhitungan_exel_nlp tf idf.xlsx"
PDF_PATH = ROOT_DIR / "Panduan_Belajar_Excel_NLP_TFIDF.pdf"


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
            fontSize=19.5,
            leading=24.5,
            textColor=colors.HexColor("#0F172A"),
            alignment=TA_LEFT,
            spaceAfter=8,
        ),
        "cover_sub": ParagraphStyle(
            "CoverSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10.0,
            leading=14.6,
            textColor=colors.HexColor("#475569"),
            spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14.0,
            leading=18.2,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=12,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.2,
            leading=15.0,
            textColor=colors.HexColor("#1E3A8A"),
            spaceBefore=10,
            spaceAfter=4,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.8,
            textColor=colors.HexColor("#1E293B"),
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.1,
            leading=13.4,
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
            leading=13.4,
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
        "formula_code": ParagraphStyle(
            "FormulaCode",
            parent=base["Code"],
            fontName="Courier-Bold",
            fontSize=8.2,
            leading=11.0,
            textColor=colors.HexColor("#1D4ED8"),
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.2,
            leading=11.5,
            textColor=colors.HexColor("#64748B"),
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=8,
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
            "Panduan Belajar Simulasi Excel (perhitungan_exel_nlp tf idf.xlsx)",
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
        "Sistem Rekomendasi Lowongan Kerja Indonesia — TF-IDF & Cosine Similarity",
    )
    canvas.restoreState()


def _load_excel_data() -> tuple[dict[str, object], dict[str, bytes]]:
    wb = openpyxl.load_workbook(EXCEL_PATH, data_only=False)
    ws1 = wb["Lembar1"]
    ws2 = wb["Lembar2"]

    docs_meta = []
    docs_tokens: dict[str, list[str]] = {}
    for r in range(5, 11):
        kode = str(ws1.cell(r, 1).value)
        posisi = str(ws1.cell(r, 2).value)
        kategori = str(ws1.cell(r, 3).value)
        raw_text = str(ws1.cell(r, 4).value)
        clean_str = str(ws1.cell(r, 5).value)
        tokens = [
            str(ws1.cell(r, c).value)
            for c in range(6, 17)
            if ws1.cell(r, c).value is not None
        ]
        docs_meta.append(
            {
                "kode": kode,
                "posisi": posisi,
                "kategori": kategori,
                "raw": raw_text,
                "clean": clean_str,
                "tokens": tokens,
            }
        )
        docs_tokens[kode] = tokens

    terms = [str(ws2.cell(r, 2).value) for r in range(7, 48)]
    corpus_keys = ["D1", "D2", "D3", "D4", "D5"]
    all_keys = corpus_keys + ["Q"]
    n_docs = len(corpus_keys)

    tf = {t: {k: docs_tokens[k].count(t) for k in all_keys} for t in terms}
    df = {t: sum(1 for k in corpus_keys if tf[t][k] > 0) for t in terms}
    idf = {t: math.log((1 + n_docs) / (1 + df[t])) + 1.0 for t in terms}
    w = {t: {k: tf[t][k] * idf[t] for k in all_keys} for t in terms}
    norms = {k: math.sqrt(sum(w[t][k] ** 2 for t in terms)) for k in all_keys}
    wnorm = {
        t: {k: (w[t][k] / norms[k] if norms[k] > 0 else 0.0) for k in all_keys}
        for t in terms
    }

    ranking = []
    for item in docs_meta[:5]:
        k = item["kode"]
        dot = sum(w[t]["Q"] * w[t][k] for t in terms)
        cos = dot / (norms["Q"] * norms[k]) if (norms["Q"] * norms[k]) > 0 else 0.0
        contribs = [
            (t, wnorm[t]["Q"] * wnorm[t][k])
            for t in terms
            if wnorm[t]["Q"] * wnorm[t][k] > 0
        ]
        contribs.sort(key=lambda x: x[1], reverse=True)
        ranking.append(
            {
                "kode": k,
                "posisi": item["posisi"],
                "dot": dot,
                "norm_q": norms["Q"],
                "norm_d": norms[k],
                "cos": cos,
                "pct": cos * 100.0,
                "contribs": contribs,
            }
        )

    images_map: dict[str, bytes] = {}
    with zipfile.ZipFile(EXCEL_PATH) as z:
        for name in z.namelist():
            if name.startswith("xl/media/") and name.endswith(".png"):
                images_map[Path(name).name] = z.read(name)

    data = {
        "docs_meta": docs_meta,
        "terms": terms,
        "tf": tf,
        "df": df,
        "idf": idf,
        "w": w,
        "norms": norms,
        "wnorm": wnorm,
        "ranking": ranking,
    }
    return data, images_map


def build_pdf(output_path: Path = PDF_PATH) -> None:
    styles = _build_styles()
    avail_w = A4[0] - 3.6 * cm
    data, images_map = _load_excel_data()

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.9 * cm,
        bottomMargin=1.9 * cm,
        title="Panduan Belajar Simulasi Excel TF-IDF dan Cosine Similarity",
        author="Sistem Rekomendasi Lowongan Kerja Indonesia",
    )

    def p(text: str, style_key: str = "body") -> Paragraph:
        return Paragraph(text, styles[style_key])

    def h1(text: str) -> Paragraph:
        return Paragraph(text, styles["h1"])

    def h2(text: str) -> Paragraph:
        return Paragraph(text, styles["h2"])

    def callout(title: str, body_html: str) -> Table:
        tbl = Table([[p(title, "callout_title")], [p(body_html, "callout_body")]], colWidths=[avail_w])
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
                    ("LINEBEFORE", (0, 0), (0, -1), 3.0, colors.HexColor("#2563EB")),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#BFDBFE")),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ]
            )
        )
        return tbl

    def styled_table(headers: list[str], rows: list[list[str]], col_widths_frac: list[float]) -> Table:
        widths = [avail_w * f for f in col_widths_frac]
        data_rows = [[p(h, "th") for h in headers]]
        for row in rows:
            data_rows.append([p(cell, "td") for cell in row])
        tbl = Table(data_rows, colWidths=widths, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        return tbl

    def step_with_formula_image(
        step_title: str,
        excel_formula: str,
        img_filename: str,
        explanation_html: str,
    ) -> Table:
        img_bytes = images_map[img_filename]
        with PilImage.open(io.BytesIO(img_bytes)) as im:
            px_w, px_h = im.size
        target_w = min(avail_w * 0.34, px_w * 0.42)
        scale = target_w / px_w
        target_h = px_h * scale
        if target_h > 62:
            s2 = 62.0 / target_h
            target_w *= s2
            target_h *= s2
        img_flow = Image(io.BytesIO(img_bytes), width=target_w, height=target_h)
        img_flow.hAlign = "CENTER"

        left_col = [
            p(f"<b>{step_title}</b>", "callout_title"),
            p(
                f"<font name='Courier-Bold' size='7.9' color='#1D4ED8'>Rumus Excel: {excel_formula}</font>",
                "callout_body",
            ),
            Spacer(1, 3),
            p(explanation_html, "callout_body"),
        ]
        card = Table(
            [[left_col, img_flow]],
            colWidths=[avail_w * 0.63, avail_w * 0.37],
        )
        card.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#F8FAFC")),
                    ("BACKGROUND", (1, 0), (1, 0), colors.white),
                    ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                    ("LINEBEFORE", (1, 0), (1, 0), 0.6, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (0, 0), "TOP"),
                    ("VALIGN", (1, 0), (1, 0), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        return card

    story = []

    # =========================================================================
    # HALAMAN 1: COVER & PETA ISI FILE EXCEL
    # =========================================================================
    story.append(p("PANDUAN BELAJAR &amp; PRESENTASI SIMULASI EXCEL", "cover_kicker"))
    story.append(
        p(
            "Memahami Isi dan Rumus di perhitungan_exel_nlp tf idf.xlsx",
            "cover_title",
        )
    )
    story.append(
        p(
            "Dokumen ini dibuat khusus sebagai buku panduan belajar langkah demi langkah isi workbook Excel "
            "<b>perhitungan_exel_nlp tf idf.xlsx</b>: apa saja yang ada di dalam <b>Lembar1</b>, <b>Lembar2</b>, "
            "dan <b>Lembar3</b>, rumus Excel apa yang bekerja di setiap sel, bagaimana arti gambar rumus matematikanya, "
            "serta contoh perhitungan angka nyatanya.",
            "cover_sub",
        )
    )

    story.append(
        callout(
            "Kenapa Harus Ada File Excel Ini?",
            "Pada aplikasi Python (<i>pemodelan_tfidf.ipynb</i> dan <i>nlp_engine.py</i>), perhitungan TF-IDF dan "
            "Cosine Similarity untuk 5.000 lowongan berjalan otomatis di balik layar dalam hitungan milidetik. "
            "Agar proses matematisnya bisa dilihat, dibuktikan, dan dipelajari secara transparan baris demi baris, "
            "dibuatlah simulasi mini memakai <b>5 lowongan contoh (D1–D5)</b> dan <b>1 kueri pencari kerja (Q)</b> "
            "di Excel menggunakan rumus aktif (bukan angka ketikan manual).",
        )
    )
    story.append(Spacer(1, 10))

    story.append(h2("Peta Lengkap Isi 3 Sheet di File Excel"))
    story.append(
        styled_table(
            ["Nama Sheet", "Bagian / Tabel yang Ada di Dalamnya", "Fungsi Utama &amp; Rumus Kunci"],
            [
                [
                    "<b>Lembar1</b><br/>(Data &amp; Preprocessing)",
                    "• <b>Tabel Utama (A4:P10)</b>: 5 lowongan korpus (D1–D5) + 1 kueri (Q) beserta kolom Token_1 s.d. Token_11.<br/>• <b>Panel Penjelasan (A12:P17)</b>: Ringkasan 5 tahap preprocessing.",
                    "Menyediakan teks bersih kata dasar yang sudah dipecah 1 token per sel agar dapat dihitung frekuensinya otomatis oleh Lembar2.",
                ],
                [
                    "<b>Lembar2</b><br/>(Pembobotan TF-IDF &amp; Normalisasi L2)",
                    "• <b>Sel C3</b>: Jumlah Dokumen Korpus (N = 5).<br/>• <b>Tabel 1 (A5:J47)</b>: Matriks TF, DF, dan IDF untuk 41 term unik.<br/>• <b>Tabel 2 (A49:H92)</b>: Bobot mentah W = TF x IDF dan Panjang Vektor ||W||.<br/>• <b>Tabel 3 (A94:H137)</b>: Vektor Ternormalisasi L2 dan verifikasi panjang = 1.<br/>• <b>Panel Kanan</b>: Penjelasan + 3 gambar rumus inti (IDF, W, W_norm).",
                    "Mengubah kata menjadi angka bobot TF-IDF dan menyetarakan panjang vektor.<br/>Rumus: <i>COUNTA, COUNTIF, LN, SQRT, SUMSQ, IF</i>.",
                ],
                [
                    "<b>Lembar3</b><br/>(Cosine Similarity &amp; Peringkat)",
                    "• <b>Tabel 1 (A4:J10)</b>: Skor Dot Product, Norm ||Q||, Norm ||Di||, Cosine Similarity, Persentase (%), Peringkat, dan Keputusan Top-3.<br/>• <b>Tabel 2 (A12:G55)</b>: Rincian kontribusi tiap kata kunci K(t, Di) + baris Total (baris 55).<br/>• <b>Panel Kanan</b>: Penjelasan + 1 gambar rumus inti Cosine Similarity.",
                    "Mengukur kemiripan kueri Q terhadap D1–D5, menentukan Top-3 terbaik, dan melacak kata mana yang membuat cocok.<br/>Rumus: <i>SUMPRODUCT, IF, RANK, SUM</i>.",
                ],
            ],
            [0.20, 0.44, 0.36],
        )
    )
    story.append(Spacer(1, 10))
    story.append(
        callout(
            "Fokus Pada 4 Rumus Inti (Perhitungan Tetap Lengkap)",
            "Agar mudah dipahami dan dijelaskan saat presentasi, panduan ini dan panel di Excel hanya menampilkan "
            "<b>4 gambar rumus inti</b> (<i>IDF, Bobot TF-IDF, Normalisasi L2, dan Cosine Similarity</i>), sedangkan "
            "seluruh <b>523 rumus perhitungan</b> di dalam tabel tetap berjalan utuh tanpa ada yang dihapus (selisih maks <i>1,11e-16</i> vs <i>scikit-learn</i>).",
        )
    )

    # =========================================================================
    # BAB 1: MEMBEDAH LEMBAR 1
    # =========================================================================
    story.append(PageBreak())
    story.append(h1("BAB 1. Membedah Lembar1 — Data Sampel &amp; Preprocessing"))
    story.append(
        p(
            "Di <b>Lembar1</b>, Excel belum menghitung angka matematis TF-IDF. Tugas sheet ini adalah menyiapkan "
            "bahan mentah berupa kata-kata dasar (<i>stemmed tokens</i>) dari 5 contoh lowongan kerja nyata "
            "(<b>D1 s.d. D5</b>) dan 1 kalimat keinginan pencari kerja (<b>Q</b>)."
        )
    )

    story.append(h2("1.1 Arti Setiap Kolom di Tabel Lembar1 (A4:P10)"))
    story.append(
        styled_table(
            ["Kolom", "Nama Header", "Isi &amp; Kegunaannya"],
            [
                ["<b>A</b>", "Kode", "Identitas baris: <b>D1–D5</b> adalah 5 dokumen korpus (lowongan), sedangkan <b>Q</b> (baris 10) adalah kueri pengguna."],
                ["<b>B &amp; C</b>", "Posisi &amp; Kategori", "Nama lowongan dan bidang pekerjaannya (misal Admin Keuangan — Administrative Staff)."],
                ["<b>D</b>", "Teks Asli", "Kalimat deskripsi asli sebelum dibersihkan (masih ada huruf kapital dan kata imbuhan/hubung)."],
                ["<b>E</b>", "Hasil Preprocessing", "Kalimat bersih setelah melalui Case Folding, Tokenisasi, Stopword Removal, dan Stemming Sastrawi."],
                ["<b>F s.d. P</b>", "Token_1 .. Token_11", "Kata-kata dari kolom E dipecah <b>1 kata per sel</b>. Ini wajib dipecah karena rumus <i>COUNTIF</i> di Lembar2 menghitung kecocokan kata per sel."],
            ],
            [0.14, 0.24, 0.62],
        )
    )

    story.append(h2("1.2 Isi Data Lengkap D1–D5 dan Q di Lembar1"))
    l1_rows = []
    for item in data["docs_meta"]:
        l1_rows.append(
            [
                f"<b>{item['kode']}</b>",
                f"<b>{item['posisi']}</b><br/>({item['kategori']})",
                item["raw"],
                f"<i>{item['clean']}</i><br/>({len(item['tokens'])} token)",
            ]
        )
    story.append(
        styled_table(
            ["Kode", "Posisi &amp; Kategori", "Teks Asli (Kolom D)", "Hasil Preprocessing &amp; Jumlah Token (Kolom E–P)"],
            l1_rows,
            [0.09, 0.23, 0.35, 0.33],
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        callout(
            "Poin Penting Saat Presentasi tentang Lembar1",
            "Perhatikan kata seperti <i>\"keuangan\"</i> berubah menjadi <b>uang</b>, <i>\"mengelola\"</i> menjadi <b>kelola</b>, "
            "dan <i>\"pembukuan\"</i> menjadi <b>buku</b>. Tujuannya agar jika user mengetik <i>\"keuangan\"</i> atau "
            "<i>\"mengatur keuangan\"</i>, tetap cocok dengan kata dasar yang sama di lowongan. Jumlah token unik dari seluruh "
            "D1–D5 dan Q ada sebanyak <b>41 kata</b> (yang kemudian didaftarkan di Lembar2).",
        )
    )

    # =========================================================================
    # BAB 2: MEMBEDAH LEMBAR 2
    # =========================================================================
    story.append(PageBreak())
    story.append(h1("BAB 2. Membedah Lembar2 — Perhitungan TF-IDF &amp; Normalisasi L2"))
    story.append(
        p(
            "<b>Lembar2</b> adalah inti perhitungan bobot kata. Di bagian atas sel <b>C3</b> terdapat rumus "
            "<b>=COUNTA(Lembar1!A5:A9)</b> yang otomatis menghitung jumlah dokumen korpus <b>N = 5</b> "
            "(hanya D1–D5, tidak termasuk Q). Lembar2 dibagi menjadi <b>3 tabel berurutan</b>."
        )
    )

    img_idf = "image1.png" if len(images_map) == 4 else "image3.png"
    img_w = "image2.png" if len(images_map) == 4 else "image4.png"
    img_wnorm = "image3.png" if len(images_map) == 4 else "image6.png"
    img_cos = "image4.png" if len(images_map) == 4 else "image11.png"

    story.append(h2("2.1 Tabel 1 (Baris 5–47): Frekuensi Kata (TF, DF) &amp; Rumus Inti 1 (IDF)"))
    story.append(
        p(
            "Tabel 1 mendaftar seluruh <b>41 term unik</b> secara alfabetis (dari <i>aktif</i> di baris 7 sampai <i>video</i> di baris 47). "
            "TF dan DF hanyalah hitungan sederhana memakai <i>COUNTIF</i>, lalu Rumus Inti 1 menghitung bobot keunikan kata (IDF):"
        )
    )
    story.append(
        step_with_formula_image(
            "Rumus Inti 1: TF, DF, dan Inverse Document Frequency — IDF(t)",
            'TF = COUNTIF(Lembar1!$F$5:$P$5, $B7)  |  DF = COUNTIF(C7:G7, ">0")  |  IDF = LN((1+$C$3)/(1+I7))+1',
            img_idf,
            "• <b>TF (Kolom C–H):</b> Menghitung berapa kali kata muncul di satu dokumen (contoh: <b>excel</b> = 1 di D1, D2, Q).<br/>"
            "• <b>DF (Kolom I):</b> Menghitung berapa banyak lowongan korpus (hanya <b>D1–D5</b>, Query Q tidak dihitung) yang memakai kata itu (<b>excel</b>: DF = 2; <b>buku</b>: DF = 1).<br/>"
            "• <b>IDF (Kolom J):</b> Contoh <b>excel</b>: <i>ln((1+5)/(1+2)) + 1 =</i> <b>1,6931</b>; <b>buku</b>: <i>ln((1+5)/(1+1)) + 1 =</i> <b>2,0986</b>. Kata langka bobotnya lebih tinggi.",
        )
    )

    story.append(h2("2.2 Tabel 2 (Baris 49–92): Rumus Inti 2 — Bobot TF-IDF Mentah &amp; Panjang Vektor"))
    story.append(
        step_with_formula_image(
            "Rumus Inti 2: Bobot W(t, d) [Baris 51–91] &amp; Panjang Vektor ||W_d||_2 [Baris 92]",
            "W = C7*$J7   |   ||W_d||_2 (Baris 92) = SQRT(SUMSQ(C51:C91))",
            img_w,
            "• <b>Bobot Mentah W (Baris 51–91):</b> Mengalikan TF dengan IDF. Contoh pada D1: <b>W(excel, D1)</b> = 1 x 1,6931 = <b>1,6931</b>; <b>W(uang, D1)</b> = <b>2,0986</b>.<br/>"
            "• <b>Panjang Vektor ||W_d||_2 (Baris 92):</b> Akar dari jumlah kuadrat seluruh 41 bobot dalam 1 kolom: "
            "<b>||D1|| = 6,4005</b>; <b>||D2|| = 5,5336</b>; <b>||D3|| = 6,6207</b>; <b>||D4|| = 5,7869</b>; <b>||D5|| = 6,2958</b>; <b>||Q|| = 5,1202</b>.",
        )
    )

    story.append(h2("2.3 Tabel 3 (Baris 94–137): Rumus Inti 3 — Normalisasi Vektor L2"))
    story.append(
        step_with_formula_image(
            "Rumus Inti 3: Vektor Ternormalisasi L2 — W_norm(t, d) [Baris 96–136]",
            "W_norm = IF(C$92=0, 0, C51/C$92)   |   Verifikasi = 1 (Baris 137) = SQRT(SUMSQ(C96:C136))",
            img_wnorm,
            "Membagi setiap bobot mentah W dengan panjang vektor dokumennya (baris 92) agar deskripsi panjang dan pendek punya skala adil "
            "(jika norm = 0 maka hasilnya 0). Contoh di D1: <b>W_norm(excel, D1)</b> = 1,6931 / 6,4005 = <b>0,2645</b>.<br/>"
            "<b>Catatan Verifikasi (Baris 137):</b> Rumus <i>=SQRT(SUMSQ(C96:C136))</i> mengecek panjang ulang dan semua kolom tepat bernilai <b>1,0000</b>.",
        )
    )

    # =========================================================================
    # BAB 3: MEMBEDAH LEMBAR 3
    # =========================================================================
    story.append(PageBreak())
    story.append(h1("BAB 3. Membedah Lembar3 — Cosine Similarity, Peringkat, &amp; Kata Cocok"))
    story.append(
        p(
            "Di <b>Lembar3</b>, seluruh bobot dari <b>Lembar2</b> digunakan untuk menjawab pertanyaan utama: "
            "<i>\"Dari kelima lowongan D1–D5, mana yang paling cocok dengan keinginan pencari kerja Q, dan berapa persen kecocokannya?\"</i>"
        )
    )

    story.append(h2("3.1 Tabel 1 (Baris 4–10): Rumus Inti 4 — Cosine Similarity &amp; Peringkat Top-3"))
    story.append(
        step_with_formula_image(
            "Rumus Inti 4: Menghitung Cosine Similarity (Kolom C s.d. G)",
            "Dot (C) = SUMPRODUCT(Lembar2!$H$51:$H$91, Lembar2!$C$51:$C$91)\nCosine (F) = IF(D6*E6=0, 0, C6/(D6*E6))   |   Verifikasi L2 (G) = SUMPRODUCT(Lembar2!$H$96:$H$136, Lembar2!$C$96:$C$136)",
            img_cos,
            "• <b>Kolom C (Dot Product):</b> Perkalian berpasangan bobot Query Q dan Dokumen Di lalu dijumlahkan (D1 = <b>18,9460</b>).<br/>"
            "• <b>Kolom D &amp; E (||Q|| dan ||Di||):</b> Mengambil panjang vektor dari Lembar2 baris 92 (||Q|| = <b>5,1202</b>, ||D1|| = <b>6,4005</b>).<br/>"
            "• <b>Kolom F (Cosine):</b> Membagi Dot Product dengan (||Q|| x ||Di||). Contoh D1: 18,9460 / (5,1202 x 6,4005) = <b>0,5781 (57,81%)</b>.<br/>"
            "• <b>Kolom G (Verifikasi L2):</b> Dot product langsung vektor W_norm menghasilkan angka identik <b>0,5781</b> (metode yang dipakai <i>scikit-learn</i>).",
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        callout(
            "Kolom H, I, &amp; J: Persentase, Peringkat, dan Keputusan Top-3",
            "• <b>Kolom H (Persentase %):</b> <code>=F6</code> dengan format persen (<i>0.00%</i>), mengubah 0,5781 menjadi <b>57,81%</b>.<br/>"
            "• <b>Kolom I (Peringkat):</b> <code>=RANK(F6, $F$6:$F$10, 0)</code> mengurutkan skor dari terbesar ke terkecil (angka 0 = descending).<br/>"
            "• <b>Kolom J (Keputusan Top-3):</b> <code>=IF(I6&lt;=3, \"Direkomendasikan\", \"Tidak Direkomendasikan\")</code>.",
        )
    )

    story.append(h2("3.2 Hasil Akhir Peringkat &amp; Rincian Kontribusi Kata (Tabel 2, Baris 12–55)"))
    rank_rows = []
    sorted_rank = sorted(data["ranking"], key=lambda x: x["cos"], reverse=True)
    for pos, r in enumerate(sorted_rank, start=1):
        top_words = ", ".join(f"{t} ({v:.4f})" for t, v in r["contribs"]) or "Tidak ada irisan kata"
        keputusan = "Direkomendasikan" if pos <= 3 else "Tidak Direkomendasikan"
        rank_rows.append(
            [
                f"<b>{pos}</b>",
                f"<b>{r['kode']}</b> — {r['posisi']}",
                f"{r['dot']:.4f}",
                f"<b>{r['cos']:.4f}</b> ({r['pct']:.2f}%)",
                f"<b>{keputusan}</b>",
                top_words,
            ]
        )
    story.append(
        styled_table(
            ["Rank", "Dokumen", "Dot (C)", "Cosine (F/G)", "Keputusan (J)", "Kata Kunci Penyumbang Skor (Tabel 2)"],
            rank_rows,
            [0.07, 0.21, 0.10, 0.16, 0.18, 0.28],
        )
    )
    story.append(Spacer(1, 6))

    story.append(
        callout(
            "Penjelasan Tabel 2 (Baris 12–55): Dari Mana Skor 57,81% Itu Berasal?",
            "Tabel 2 cuma memecah skor Cosine (Kolom G) kata demi kata memakai rumus <code>=Lembar2!$H96*Lembar2!C96</code>, "
            "lalu menjumlahkannya kembali di baris 55 dengan <code>=SUM(C14:C54)</code>.<br/>"
            "Untuk <b>D1 Admin Keuangan</b>, 5 kata yang cocok adalah <b>buku (0,1344) + kuasa (0,1344) + uang (0,1344) + excel (0,0875) + lapor (0,0875) = 0,5781 (57,81%)</b>. "
            "Bagian inilah yang menjadi dasar fitur <i>Kata cocok</i> pada tampilan web.",
        )
    )

    # =========================================================================
    # HALAMAN TERAKHIR: KAMUS RUMUS & TANYA JAWAB PRESENTASI
    # =========================================================================
    story.append(PageBreak())
    story.append(h1("BAB 4. Kamus Fungsi Excel &amp; Panduan Tanya Jawab Presentasi"))
    story.append(h2("4.1 Daftar Fungsi Excel yang Dipakai"))
    story.append(
        styled_table(
            ["Fungsi / Simbol", "Arti &amp; Fungsinya dalam Simulasi Ini"],
            [
                ["<b>=COUNTA(range)</b>", "Menghitung jumlah sel yang tidak kosong (dipakai di Lembar2!C3 untuk menghitung N = 5 dokumen)."],
                ['<b>=COUNTIF(range, kriteria)</b>', "Menghitung berapa sel yang cocok (dipakai untuk TF per kata, dan untuk DF memakai kriteria <i>\"&gt;0\"</i>)."],
                ["<b>=LN(x)</b>", "Menghitung logaritma natural berbasis <i>e</i> pada rumus smooth IDF: <i>LN((1+N)/(1+DF)) + 1</i>."],
                ["<b>=SUMSQ(range)</b> &amp; <b>=SQRT(x)</b>", "<i>SUMSQ</i> menjumlahkan kuadrat seluruh angka; <i>SQRT</i> mengambil akar kuadratnya untuk panjang vektor L2."],
                ["<b>=SUMPRODUCT(A, B)</b>", "Mengalikan sel-sel di range A dan B secara berpasangan lalu menjumlahkannya (Dot Product)."],
                ["<b>=IF(uji, benar, salah)</b>", "Pengaman pembagian nol (jika penyebut 0 maka hasil 0) serta penentu label <i>Direkomendasikan</i>."],
                ["<b>=RANK(nilai, daftar, 0)</b>", "Menentukan peringkat skor dari yang paling tinggi (urutan 0 = terbesar di peringkat 1)."],
                ["<b>Tanda Dolar ($)</b>", "Mengunci kolom/baris (contoh: <i>$C$3</i> atau <i>$H$51:$H$91</i>) supaya alamat sel tidak bergeser saat rumus ditarik."],
            ],
            [0.27, 0.73],
        )
    )

    story.append(h2("4.2 Tanya Jawab yang Sering Ditanyakan Saat Presentasi"))
    qa_rows = [
        [
            "Kenapa Query (Q) tidak ikut dihitung pada kolom DF?",
            "Karena DF (<i>Document Frequency</i>) hanya mengukur seberapa sering suatu kata muncul di <b>database korpus lowongan (D1–D5)</b>. Query adalah input baru dari pencari kerja yang bisa berubah setiap saat.",
        ],
        [
            "Kenapa rumus IDF memakai (1+N)/(1+DF) lalu ditambah 1?",
            "Itu disebut <i>smooth IDF</i> (standar <i>scikit-learn</i>). Tambahan +1 di penyebut mencegah pembagian dengan nol jika suatu kata baru sama sekali tidak ada di korpus, dan +1 di luar logaritma memastikan kata yang muncul di semua dokumen tetap punya bobot minimal 1 (bukan 0).",
        ],
        [
            "Kenapa bobot W harus dinormalisasi L2 di Tabel 3?",
            "Supaya panjang deskripsi lowongan tidak membuat perhitungan berat sebelah. Tanpa normalisasi, lowongan dengan teks sangat panjang cenderung menang hanya karena katanya banyak. Setelah normalisasi L2, panjang setiap vektor sama (= 1).",
        ],
        [
            "Apa bedanya Kolom F dan Kolom G di Lembar3 kalau hasilnya sama?",
            "Kolom F menghitung Cosine Similarity secara klasik dari bobot mentah (Dot Product dibagi perkalian dua Norm), sedangkan Kolom G menghitung langsung dari vektor ternormalisasi L2. Keduanya menghasilkan angka persis sama (<i>0,5781</i> untuk D1) sebagai verifikasi ganda bahwa hitungan kita akurat.",
        ],
        [
            "Kenapa D4 (Supir Pengiriman) ikut masuk Top-3 padahal Q mencari Admin?",
            "Karena pada simulasi mini ini hanya ada 5 dokumen dan Q mengandung kata <i>\"barang\"</i> yang juga muncul di D4 (<i>\"mengantar barang logistik\"</i>), menghasilkan kemiripan kecil <b>9,68%</b>. Sementara D3 (Perawat) dan D5 (Editor Video) bernilai <b>0%</b>. Pada sistem aplikasi web nyata, korpusnya 5.000 lowongan dan Top-6 teratas pasti diisi lowongan admin/keuangan yang skornya jauh lebih tinggi.",
        ],
    ]
    story.append(styled_table(["Pertanyaan Penguji / Dosen", "Jawaban Singkat &amp; Jelas"], qa_rows, [0.35, 0.65]))

    doc.build(story, onFirstPage=_draw_page_chrome, onLaterPages=_draw_page_chrome)
    print(f"Generated Excel study PDF: {output_path}")


if __name__ == "__main__":
    build_pdf()
