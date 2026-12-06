from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from nlp_engine import compute_simulation_python


def build_excel_simulation(output_path: Path) -> None:
    """Buat workbook Excel simulasi perhitungan TF-IDF & Cosine Similarity berbasis rumus aktif."""
    sim = compute_simulation_python()
    docs = sim["doc_details"]
    query = sim["query_detail"]
    vocab = sim["vocab"]
    n_terms = len(vocab)
    max_tokens = max(len(d["stemmed_tokens"]) for d in docs + [query])
    token_cols = max(10, max_tokens)

    wb = Workbook()

    # Palet gaya akademik bersih
    font_family = "Calibri"
    title_fill = PatternFill("solid", fgColor="1E293B")
    sub_fill = PatternFill("solid", fgColor="F1F5F9")
    hdr_fill = PatternFill("solid", fgColor="334155")
    sec_fill = PatternFill("solid", fgColor="E2E8F0")
    input_fill = PatternFill("solid", fgColor="EFF6FF")
    zebra_fill = PatternFill("solid", fgColor="F8FAFC")
    accent_fill = PatternFill("solid", fgColor="FEF2F2")
    total_fill = PatternFill("solid", fgColor="E2E8F0")

    title_font = Font(name=font_family, size=13, bold=True, color="FFFFFF")
    sub_font = Font(name=font_family, size=10, italic=True, color="334155")
    sec_font = Font(name=font_family, size=10, bold=True, color="0F172A")
    hdr_font = Font(name=font_family, size=10, bold=True, color="FFFFFF")
    body_font = Font(name=font_family, size=10, color="0F172A")
    bold_font = Font(name=font_family, size=10, bold=True, color="0F172A")

    thin = Side(style="thin", color="CBD5E1")
    med_bottom = Side(style="medium", color="475569")
    cell_border = Border(left=thin, right=thin, top=thin, bottom=thin)
    total_border = Border(left=thin, right=thin, top=thin, bottom=med_bottom)

    align_left = Alignment(horizontal="left", vertical="center", wrap_text=True)
    align_center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    align_right = Alignment(horizontal="right", vertical="center")

    mono_font = Font(name="Consolas", size=9.5, color="0F172A")
    note_hdr_fill = PatternFill("solid", fgColor="1E3A8A")
    note_sec_fill = PatternFill("solid", fgColor="DBEAFE")
    note_bg_fill = PatternFill("solid", fgColor="F8FAFC")

    def _set_formula_text(cell, formula_str: str) -> None:
        cell.value = "placeholder"
        cell._value = formula_str
        cell.data_type = "s"
        cell.quotePrefix = True

    def _draw_formula_guide(
        ws,
        start_row: int,
        start_col: int,
        title: str,
        rows_data: list[tuple[str, str, str]],
    ) -> None:
        ws.merge_cells(
            start_row=start_row,
            start_column=start_col,
            end_row=start_row,
            end_column=start_col + 2,
        )
        t_cell = ws.cell(row=start_row, column=start_col, value=title)
        t_cell.font = sec_font
        t_cell.alignment = align_left
        for c_i in range(start_col, start_col + 3):
            ws.cell(row=start_row, column=c_i).border = cell_border
            ws.cell(row=start_row, column=c_i).fill = note_sec_fill
        ws.row_dimensions[start_row].height = max(
            ws.row_dimensions[start_row].height or 22, 22
        )

        hdr_r = start_row + 1
        guide_headers = [
            "Bagian / Kolom",
            "Rumus Excel yang Dipakai (Contoh)",
            "Keterangan & Rumus Matematis",
        ]
        ws.row_dimensions[hdr_r].height = max(
            ws.row_dimensions[hdr_r].height or 24, 24
        )
        for offset_c, h_txt in enumerate(guide_headers):
            hc = ws.cell(row=hdr_r, column=start_col + offset_c, value=h_txt)
            hc.font = hdr_font
            hc.fill = note_hdr_fill
            hc.alignment = align_center
            hc.border = cell_border

        for offset_r, (bagian, rumus_excel, ket) in enumerate(rows_data):
            rr = start_row + 2 + offset_r
            ws.row_dimensions[rr].height = max(
                ws.row_dimensions[rr].height or 19, 26
            )
            c_bag = ws.cell(row=rr, column=start_col, value=bagian)
            c_bag.font = bold_font
            c_bag.fill = note_bg_fill
            c_bag.alignment = align_left
            c_bag.border = cell_border

            c_rum = ws.cell(row=rr, column=start_col + 1)
            if rumus_excel.startswith("="):
                _set_formula_text(c_rum, rumus_excel)
            else:
                c_rum.value = rumus_excel
            c_rum.font = mono_font
            c_rum.fill = input_fill
            c_rum.alignment = align_left
            c_rum.border = cell_border

            c_ket = ws.cell(row=rr, column=start_col + 2, value=ket)
            c_ket.font = body_font
            c_ket.fill = note_bg_fill
            c_ket.alignment = align_left
            c_ket.border = cell_border

    # =========================================================================
    # SHEET 1: DATA DAN PREPROCESSING
    # =========================================================================
    ws1 = wb.active
    ws1.title = "1_Data_dan_Preprocessing"
    ws1.views.sheetView[0].showGridLines = True

    last_col_s1 = 5 + token_cols
    ws1.merge_cells(start_row=1, start_column=1, end_row=1, end_column=last_col_s1)
    ws1["A1"] = "SIMULASI DATA SAMPEL DAN TEXT PREPROCESSING (KORPUS MINI LOWONGAN KERJA INDONESIA)"
    ws1["A1"].font = title_font
    ws1["A1"].fill = title_fill
    ws1["A1"].alignment = align_left
    ws1.row_dimensions[1].height = 28

    ws1.merge_cells(start_row=2, start_column=1, end_row=2, end_column=last_col_s1)
    ws1["A2"] = (
        "Tahapan: Case Folding -> Tokenisasi Alfabet -> Stopword Removal (Indonesia) -> "
        "Stemming Sastrawi. Tiap token disimpan per kolom untuk dasar COUNTIF di Sheet 2."
    )
    ws1["A2"].font = sub_font
    ws1["A2"].fill = sub_fill
    ws1["A2"].alignment = align_left
    ws1.row_dimensions[2].height = 22

    headers_s1 = [
        "Kode",
        "Posisi / Sumber",
        "Kategori / Tipe",
        "Teks Asli (Deskripsi Lowongan / Query)",
        "Hasil Preprocessing (String)",
    ] + [f"Token_{i}" for i in range(1, token_cols + 1)]

    hdr_row_s1 = 4
    ws1.row_dimensions[hdr_row_s1].height = 24
    for c_idx, h_text in enumerate(headers_s1, start=1):
        cell = ws1.cell(row=hdr_row_s1, column=c_idx, value=h_text)
        cell.font = hdr_font
        cell.fill = hdr_fill
        cell.alignment = align_center
        cell.border = cell_border

    all_items = docs + [query]
    doc_row_map: dict[str, int] = {}
    for offset, item in enumerate(all_items):
        r = 5 + offset
        doc_row_map[item["kode"]] = r
        ws1.row_dimensions[r].height = 28
        row_fill = accent_fill if item["kode"] == "Q" else (zebra_fill if offset % 2 else input_fill)

        vals = [
            item["kode"],
            item["judul"],
            item["tipe"],
            item["teks"],
            item["final_text"],
        ]
        for c_idx, val in enumerate(vals, start=1):
            c = ws1.cell(row=r, column=c_idx, value=val)
            c.font = bold_font if c_idx == 1 else body_font
            c.fill = row_fill
            c.border = cell_border
            c.alignment = align_center if c_idx in (1, 3) else align_left

        toks = item["stemmed_tokens"]
        for t_i in range(token_cols):
            c = ws1.cell(
                row=r,
                column=6 + t_i,
                value=toks[t_i] if t_i < len(toks) else "",
            )
            c.font = body_font
            c.fill = row_fill
            c.border = cell_border
            c.alignment = align_center

    ws1.column_dimensions["A"].width = 8
    ws1.column_dimensions["B"].width = 20
    ws1.column_dimensions["C"].width = 16
    ws1.column_dimensions["D"].width = 56
    ws1.column_dimensions["E"].width = 42
    for t_i in range(token_cols):
        ws1.column_dimensions[get_column_letter(6 + t_i)].width = 12
    ws1.freeze_panes = "A5"

    # =========================================================================
    # SHEET 2: PERHITUNGAN TF, DF, IDF, TF-IDF MENTAH, L2 NORM, DAN NORMALISASI
    # =========================================================================
    ws2 = wb.create_sheet("2_Perhitungan_TF_IDF")
    ws2.views.sheetView[0].showGridLines = True

    ws2.merge_cells("A1:J1")
    ws2["A1"] = "PERHITUNGAN TF, DF, IDF, BOBOT TF-IDF, DAN NORMALISASI VEKTOR L2"
    ws2["A1"].font = title_font
    ws2["A1"].fill = title_fill
    ws2["A1"].alignment = align_left
    ws2.row_dimensions[1].height = 28

    ws2.merge_cells("A2:J2")
    ws2["A2"] = (
        "Rumus mengacu scikit-learn TfidfVectorizer(smooth_idf=True, norm='l2'): "
        "IDF = LN((1 + N) / (1 + DF)) + 1  |  W = TF * IDF  |  W_norm = W / ||W||"
    )
    ws2["A2"].font = sub_font
    ws2["A2"].fill = sub_fill
    ws2["A2"].alignment = align_left
    ws2.row_dimensions[2].height = 22

    ws2.merge_cells("A3:B3")
    ws2["A3"] = "Jumlah Dokumen Korpus (N)"
    ws2["A3"].font = bold_font
    ws2["A3"].fill = sec_fill
    ws2["A3"].alignment = align_left
    ws2["A3"].border = cell_border
    ws2["B3"].border = cell_border

    c_n = ws2["C3"]
    c_n.value = "=COUNTA('1_Data_dan_Preprocessing'!A5:A9)"
    c_n.font = bold_font
    c_n.fill = input_fill
    c_n.alignment = align_center
    c_n.border = cell_border
    c_n.number_format = "0"
    ws2.row_dimensions[3].height = 22

    tok_start_col = get_column_letter(6)
    tok_end_col = get_column_letter(5 + token_cols)

    # --- TABEL 1: TF, DF, IDF ---
    r_sec1 = 5
    ws2.merge_cells(start_row=r_sec1, start_column=1, end_row=r_sec1, end_column=10)
    ws2.cell(row=r_sec1, column=1, value="TABEL 1. TERM FREQUENCY (TF), DOCUMENT FREQUENCY (DF), DAN IDF").font = sec_font
    ws2.cell(row=r_sec1, column=1).fill = sec_fill
    ws2.row_dimensions[r_sec1].height = 22

    r_hdr1 = 6
    headers_t1 = ["No", "Term (Stemmed)", "D1", "D2", "D3", "D4", "D5", "Query (Q)", "DF (D1:D5)", "IDF"]
    ws2.row_dimensions[r_hdr1].height = 24
    for c_idx, h_text in enumerate(headers_t1, start=1):
        c = ws2.cell(row=r_hdr1, column=c_idx, value=h_text)
        c.font = hdr_font
        c.fill = hdr_fill
        c.alignment = align_center
        c.border = cell_border

    tf_start = 7
    tf_end = tf_start + n_terms - 1
    doc_codes_all = ["D1", "D2", "D3", "D4", "D5", "Q"]

    for i, term in enumerate(vocab):
        r = tf_start + i
        ws2.row_dimensions[r].height = 19
        r_fill = zebra_fill if i % 2 else PatternFill(fill_type=None)

        c_no = ws2.cell(row=r, column=1, value=i + 1)
        c_term = ws2.cell(row=r, column=2, value=term)
        c_no.alignment = align_center
        c_term.alignment = align_left
        c_no.font = body_font
        c_term.font = bold_font

        for d_offset, code in enumerate(doc_codes_all):
            col = 3 + d_offset
            src_r = doc_row_map[code]
            formula = f"=COUNTIF('1_Data_dan_Preprocessing'!${tok_start_col}${src_r}:${tok_end_col}${src_r}, $B{r})"
            c = ws2.cell(row=r, column=col, value=formula)
            c.font = body_font
            c.alignment = align_center
            c.number_format = "0"
            if code == "Q":
                c.fill = accent_fill

        c_df = ws2.cell(row=r, column=9, value=f'=COUNTIF(C{r}:G{r}, ">0")')
        c_df.font = body_font
        c_df.alignment = align_center
        c_df.number_format = "0"

        c_idf = ws2.cell(row=r, column=10, value=f"=LN((1+$C$3)/(1+I{r}))+1")
        c_idf.font = body_font
        c_idf.alignment = align_right
        c_idf.number_format = "0.0000"

        for col in range(1, 11):
            cell = ws2.cell(row=r, column=col)
            cell.border = cell_border
            if col != 8 and r_fill.fill_type:
                cell.fill = r_fill

    # --- TABEL 2: BOBOT TF-IDF MENTAH (W = TF * IDF) & L2 NORM ---
    r_sec2 = tf_end + 2
    ws2.merge_cells(start_row=r_sec2, start_column=1, end_row=r_sec2, end_column=8)
    ws2.cell(
        row=r_sec2,
        column=1,
        value="TABEL 2. BOBOT TF-IDF MENTAH (W = TF * IDF) DAN PANJANG VEKTOR (L2 NORM)",
    ).font = sec_font
    ws2.cell(row=r_sec2, column=1).fill = sec_fill
    ws2.row_dimensions[r_sec2].height = 22

    r_hdr2 = r_sec2 + 1
    headers_t2 = ["No", "Term (Stemmed)", "D1", "D2", "D3", "D4", "D5", "Query (Q)"]
    ws2.row_dimensions[r_hdr2].height = 24
    for c_idx, h_text in enumerate(headers_t2, start=1):
        c = ws2.cell(row=r_hdr2, column=c_idx, value=h_text)
        c.font = hdr_font
        c.fill = hdr_fill
        c.alignment = align_center
        c.border = cell_border

    w_start = r_hdr2 + 1
    w_end = w_start + n_terms - 1
    for i in range(n_terms):
        r = w_start + i
        tf_r = tf_start + i
        ws2.row_dimensions[r].height = 19
        r_fill = zebra_fill if i % 2 else PatternFill(fill_type=None)

        c_no = ws2.cell(row=r, column=1, value=i + 1)
        c_term = ws2.cell(row=r, column=2, value=f"=B{tf_r}")
        c_no.alignment = align_center
        c_term.alignment = align_left
        c_no.font = body_font
        c_term.font = bold_font

        for col in range(3, 9):
            col_let = get_column_letter(col)
            c = ws2.cell(row=r, column=col, value=f"={col_let}{tf_r}*$J{tf_r}")
            c.font = body_font
            c.alignment = align_right
            c.number_format = "0.0000"
            if col == 8:
                c.fill = accent_fill

        for col in range(1, 9):
            cell = ws2.cell(row=r, column=col)
            cell.border = cell_border
            if col != 8 and r_fill.fill_type:
                cell.fill = r_fill

    norm_row = w_end + 1
    ws2.row_dimensions[norm_row].height = 22
    ws2.cell(row=norm_row, column=1, value="").fill = total_fill
    ws2.cell(row=norm_row, column=1).border = total_border
    c_nlbl = ws2.cell(row=norm_row, column=2, value="Panjang Vektor ||W|| (L2 Norm)")
    c_nlbl.font = bold_font
    c_nlbl.fill = total_fill
    c_nlbl.alignment = align_left
    c_nlbl.border = total_border

    for col in range(3, 9):
        col_let = get_column_letter(col)
        c = ws2.cell(
            row=norm_row,
            column=col,
            value=f"=SQRT(SUMSQ({col_let}{w_start}:{col_let}{w_end}))",
        )
        c.font = bold_font
        c.fill = total_fill
        c.alignment = align_right
        c.border = total_border
        c.number_format = "0.0000"

    # --- TABEL 3: VEKTOR TF-IDF TERNORMALISASI L2 ---
    r_sec3 = norm_row + 2
    ws2.merge_cells(start_row=r_sec3, start_column=1, end_row=r_sec3, end_column=8)
    ws2.cell(
        row=r_sec3,
        column=1,
        value="TABEL 3. VEKTOR TF-IDF TERNORMALISASI L2 (W_norm = W / ||W||)",
    ).font = sec_font
    ws2.cell(row=r_sec3, column=1).fill = sec_fill
    ws2.row_dimensions[r_sec3].height = 22

    r_hdr3 = r_sec3 + 1
    ws2.row_dimensions[r_hdr3].height = 24
    for c_idx, h_text in enumerate(headers_t2, start=1):
        c = ws2.cell(row=r_hdr3, column=c_idx, value=h_text)
        c.font = hdr_font
        c.fill = hdr_fill
        c.alignment = align_center
        c.border = cell_border

    n_start = r_hdr3 + 1
    n_end = n_start + n_terms - 1
    for i in range(n_terms):
        r = n_start + i
        tf_r = tf_start + i
        w_r = w_start + i
        ws2.row_dimensions[r].height = 19
        r_fill = zebra_fill if i % 2 else PatternFill(fill_type=None)

        c_no = ws2.cell(row=r, column=1, value=i + 1)
        c_term = ws2.cell(row=r, column=2, value=f"=B{tf_r}")
        c_no.alignment = align_center
        c_term.alignment = align_left
        c_no.font = body_font
        c_term.font = bold_font

        for col in range(3, 9):
            col_let = get_column_letter(col)
            c = ws2.cell(
                row=r,
                column=col,
                value=f"=IF({col_let}${norm_row}=0, 0, {col_let}{w_r}/{col_let}${norm_row})",
            )
            c.font = body_font
            c.alignment = align_right
            c.number_format = "0.0000"
            if col == 8:
                c.fill = accent_fill

        for col in range(1, 9):
            cell = ws2.cell(row=r, column=col)
            cell.border = cell_border
            if col != 8 and r_fill.fill_type:
                cell.fill = r_fill

    n_verify_row = n_end + 1
    ws2.row_dimensions[n_verify_row].height = 22
    ws2.cell(row=n_verify_row, column=1, value="").fill = total_fill
    ws2.cell(row=n_verify_row, column=1).border = total_border
    c_vlbl = ws2.cell(row=n_verify_row, column=2, value="Verifikasi Panjang Vektor (= 1)")
    c_vlbl.font = bold_font
    c_vlbl.fill = total_fill
    c_vlbl.alignment = align_left
    c_vlbl.border = total_border

    for col in range(3, 9):
        col_let = get_column_letter(col)
        c = ws2.cell(
            row=n_verify_row,
            column=col,
            value=f"=SQRT(SUMSQ({col_let}{n_start}:{col_let}{n_end}))",
        )
        c.font = bold_font
        c.fill = total_fill
        c.alignment = align_right
        c.border = total_border
        c.number_format = "0.0000"

    ws2.column_dimensions["A"].width = 6
    ws2.column_dimensions["B"].width = 28
    for col in range(3, 11):
        ws2.column_dimensions[get_column_letter(col)].width = 12
    ws2.column_dimensions["K"].width = 3.5
    ws2.column_dimensions["L"].width = 27
    ws2.column_dimensions["M"].width = 54
    ws2.column_dimensions["N"].width = 44

    _draw_formula_guide(
        ws2,
        r_sec1,
        12,
        "KETERANGAN RUMUS — PARAMETER N & TABEL 1 (TF, DF, IDF)",
        [
            (
                "Jumlah Dokumen N (C3)",
                "=COUNTA('1_Data_dan_Preprocessing'!A5:A9)",
                "Menghitung jumlah dokumen korpus D1..D5 (N = 5)",
            ),
            (
                "TF Dokumen & Query (C7:H7)",
                f"=COUNTIF('1_Data_dan_Preprocessing'!${tok_start_col}$5:${tok_end_col}$5, $B7)",
                "TF(t, d): frekuensi kemunculan term B7 pada baris token dokumen",
            ),
            (
                "Document Frequency DF (I7)",
                '=COUNTIF(C7:G7, ">0")',
                "DF(t): banyaknya dokumen korpus (D1..D5) yang mengandung term (TF > 0)",
            ),
            (
                "Bobot IDF (J7)",
                "=LN((1+$C$3)/(1+I7))+1",
                "Smoothed IDF (scikit-learn): ln((1 + N) / (1 + DF)) + 1",
            ),
        ],
    )

    _draw_formula_guide(
        ws2,
        r_sec2,
        12,
        "KETERANGAN RUMUS — TABEL 2 (BOBOT MENTAH & L2 NORM)",
        [
            (
                f"Referensi Term (B{w_start})",
                "=B7",
                "Mengambil nama term langsung dari Tabel 1",
            ),
            (
                f"Bobot TF-IDF Mentah (C{w_start}:H{w_start})",
                "=C7*$J7",
                "W(t, d) = TF(t, d) * IDF(t)",
            ),
            (
                f"Panjang Vektor ||W|| (C{norm_row}:H{norm_row})",
                f"=SQRT(SUMSQ(C{w_start}:C{w_end}))",
                "L2 Norm: akar dari jumlah kuadrat seluruh bobot mentah W",
            ),
        ],
    )

    _draw_formula_guide(
        ws2,
        r_sec3,
        12,
        "KETERANGAN RUMUS — TABEL 3 (NORMALISASI VEKTOR L2)",
        [
            (
                f"Referensi Term (B{n_start})",
                "=B7",
                "Mengambil nama term langsung dari Tabel 1",
            ),
            (
                f"Vektor Ternormalisasi (C{n_start}:H{n_start})",
                f"=IF(C${norm_row}=0, 0, C{w_start}/C${norm_row})",
                "W_norm(t, d) = W(t, d) / ||W|| (bernilai 0 jika panjang vektor 0)",
            ),
            (
                f"Verifikasi Norm = 1 (C{n_verify_row}:H{n_verify_row})",
                f"=SQRT(SUMSQ(C{n_start}:C{n_end}))",
                "Membuktikan panjang vektor setelah normalisasi L2 bernilai 1,0000",
            ),
        ],
    )
    ws2.freeze_panes = "C7"

    # =========================================================================
    # SHEET 3: COSINE SIMILARITY DAN PERINGKAT REKOMENDASI
    # =========================================================================
    ws3 = wb.create_sheet("3_Cosine_Similarity_Ranking")
    ws3.views.sheetView[0].showGridLines = True

    ws3.merge_cells("A1:J1")
    ws3["A1"] = "PERHITUNGAN COSINE SIMILARITY, PERINGKAT REKOMENDASI, DAN KONTRIBUSI TERM"
    ws3["A1"].font = title_font
    ws3["A1"].fill = title_fill
    ws3["A1"].alignment = align_left
    ws3.row_dimensions[1].height = 28

    ws3.merge_cells("A2:J2")
    ws3["A2"] = (
        "Cosine(Q, Di) = DotProduct(W_Q, W_Di) / (||W_Q|| * ||W_Di||) "
        "= SUM(W_norm(Q) * W_norm(Di))"
    )
    ws3["A2"].font = sub_font
    ws3["A2"].fill = sub_fill
    ws3["A2"].alignment = align_left
    ws3.row_dimensions[2].height = 22

    ws3.merge_cells("A4:J4")
    ws3["A4"] = "TABEL 1. PERHITUNGAN COSINE SIMILARITY DAN PERINGKAT TOP-3 REKOMENDASI"
    ws3["A4"].font = sec_font
    ws3["A4"].fill = sec_fill
    ws3.row_dimensions[4].height = 22

    headers_s3 = [
        "Kode",
        "Judul Konten",
        "Dot Product (W_Q . W_Di)",
        "Norm Query ||Q||",
        "Norm Dokumen ||Di||",
        "Cosine Similarity",
        "Verifikasi (Dot L2)",
        "Persentase (%)",
        "Peringkat",
        "Keputusan Top-3",
    ]
    ws3.row_dimensions[5].height = 28
    for c_idx, h_text in enumerate(headers_s3, start=1):
        c = ws3.cell(row=5, column=c_idx, value=h_text)
        c.font = hdr_font
        c.fill = hdr_fill
        c.alignment = align_center
        c.border = cell_border

    doc_col_map = {"D1": "C", "D2": "D", "D3": "E", "D4": "F", "D5": "G"}
    s3_start, s3_end = 6, 10

    for i, doc in enumerate(docs):
        r = s3_start + i
        code = doc["kode"]
        src_r = doc_row_map[code]
        d_col = doc_col_map[code]
        ws3.row_dimensions[r].height = 22
        r_fill = zebra_fill if i % 2 else PatternFill(fill_type=None)

        row_formulas = [
            f"='1_Data_dan_Preprocessing'!A{src_r}",
            f"='1_Data_dan_Preprocessing'!B{src_r}",
            f"=SUMPRODUCT('2_Perhitungan_TF_IDF'!$H${w_start}:$H${w_end}, '2_Perhitungan_TF_IDF'!${d_col}${w_start}:${d_col}${w_end})",
            f"='2_Perhitungan_TF_IDF'!$H${norm_row}",
            f"='2_Perhitungan_TF_IDF'!${d_col}${norm_row}",
            f"=IF(D{r}*E{r}=0, 0, C{r}/(D{r}*E{r}))",
            f"=SUMPRODUCT('2_Perhitungan_TF_IDF'!$H${n_start}:$H${n_end}, '2_Perhitungan_TF_IDF'!${d_col}${n_start}:${d_col}${n_end})",
            f"=F{r}",
            f"=RANK(F{r}, $F${s3_start}:$F${s3_end}, 0)",
            f'=IF(I{r}<=3, "Direkomendasikan", "Tidak Direkomendasikan")',
        ]
        formats = [None, None, "0.0000", "0.0000", "0.0000", "0.0000", "0.0000", "0.00%", "0", None]
        aligns = [
            align_center,
            align_left,
            align_right,
            align_right,
            align_right,
            align_right,
            align_right,
            align_right,
            align_center,
            align_center,
        ]

        for c_idx, (val, num_fmt, alg) in enumerate(zip(row_formulas, formats, aligns), start=1):
            c = ws3.cell(row=r, column=c_idx, value=val)
            c.font = bold_font if c_idx in (1, 6, 9) else body_font
            c.alignment = alg
            c.border = cell_border
            if num_fmt:
                c.number_format = num_fmt
            if r_fill.fill_type:
                c.fill = r_fill

    # --- TABEL 2: RINCIAN KONTRIBUSI PER TERM ---
    r_csec = 12
    ws3.merge_cells(start_row=r_csec, start_column=1, end_row=r_csec, end_column=7)
    ws3.cell(
        row=r_csec,
        column=1,
        value="TABEL 2. RINCIAN KONTRIBUSI BOBOT PER TERM (W_norm(Q) * W_norm(Di))",
    ).font = sec_font
    ws3.cell(row=r_csec, column=1).fill = sec_fill
    ws3.row_dimensions[r_csec].height = 22

    r_chdr = 13
    headers_c = ["No", "Term (Stemmed)", "D1", "D2", "D3", "D4", "D5"]
    ws3.row_dimensions[r_chdr].height = 24
    for c_idx, h_text in enumerate(headers_c, start=1):
        c = ws3.cell(row=r_chdr, column=c_idx, value=h_text)
        c.font = hdr_font
        c.fill = hdr_fill
        c.alignment = align_center
        c.border = cell_border

    c_start = 14
    c_end = c_start + n_terms - 1
    for i in range(n_terms):
        r = c_start + i
        n_r = n_start + i
        ws3.row_dimensions[r].height = 19
        r_fill = zebra_fill if i % 2 else PatternFill(fill_type=None)

        c_no = ws3.cell(row=r, column=1, value=i + 1)
        c_term = ws3.cell(row=r, column=2, value=f"='2_Perhitungan_TF_IDF'!B{n_r}")
        c_no.alignment = align_center
        c_term.alignment = align_left
        c_no.font = body_font
        c_term.font = bold_font
        c_no.border = cell_border
        c_term.border = cell_border
        if r_fill.fill_type:
            c_no.fill = r_fill
            c_term.fill = r_fill

        for d_idx, code in enumerate(["D1", "D2", "D3", "D4", "D5"]):
            col = 3 + d_idx
            d_col = doc_col_map[code]
            c = ws3.cell(
                row=r,
                column=col,
                value=f"='2_Perhitungan_TF_IDF'!$H{n_r}*'2_Perhitungan_TF_IDF'!{d_col}{n_r}",
            )
            c.font = body_font
            c.alignment = align_right
            c.border = cell_border
            c.number_format = "0.0000"
            if r_fill.fill_type:
                c.fill = r_fill

    c_total_row = c_end + 1
    ws3.row_dimensions[c_total_row].height = 22
    ws3.cell(row=c_total_row, column=1, value="").fill = total_fill
    ws3.cell(row=c_total_row, column=1).border = total_border
    c_tlbl = ws3.cell(row=c_total_row, column=2, value="Total Kontribusi (= Cosine Similarity)")
    c_tlbl.font = bold_font
    c_tlbl.fill = total_fill
    c_tlbl.alignment = align_left
    c_tlbl.border = total_border

    for d_idx in range(5):
        col = 3 + d_idx
        col_let = get_column_letter(col)
        c = ws3.cell(
            row=c_total_row,
            column=col,
            value=f"=SUM({col_let}{c_start}:{col_let}{c_end})",
        )
        c.font = bold_font
        c.fill = total_fill
        c.alignment = align_right
        c.border = total_border
        c.number_format = "0.0000"

    col_widths_s3 = {1: 8, 2: 26, 3: 20, 4: 16, 5: 18, 6: 17, 7: 18, 8: 14, 9: 11, 10: 23}
    for col, w in col_widths_s3.items():
        ws3.column_dimensions[get_column_letter(col)].width = w
    ws3.column_dimensions["K"].width = 3.5
    ws3.column_dimensions["L"].width = 27
    ws3.column_dimensions["M"].width = 58
    ws3.column_dimensions["N"].width = 44

    _draw_formula_guide(
        ws3,
        4,
        12,
        "KETERANGAN RUMUS — TABEL 1 (COSINE SIMILARITY & PERINGKAT)",
        [
            (
                "Kode & Posisi (A6:B6)",
                "='1_Data_dan_Preprocessing'!A5  (dan B5)",
                "Mengambil kode dokumen dan nama posisi dari Sheet 1",
            ),
            (
                "Dot Product Mentah (C6)",
                f"=SUMPRODUCT('2_Perhitungan_TF_IDF'!$H${w_start}:$H${w_end}, '2_Perhitungan_TF_IDF'!$C${w_start}:$C${w_end})",
                "DotProduct(W_Q, W_Di) = jumlah perkalian bobot mentah Query dan Dokumen",
            ),
            (
                "Norm ||Q|| & ||Di|| (D6:E6)",
                f"='2_Perhitungan_TF_IDF'!$H${norm_row}  (dan $C${norm_row})",
                "Mengambil panjang vektor L2 Query ||Q|| dan Dokumen ||Di|| dari Sheet 2",
            ),
            (
                "Cosine & Verifikasi L2 (F6:G6)",
                "=IF(D6*E6=0, 0, C6/(D6*E6))  |  =SUMPRODUCT(...W_norm...)",
                "Cosine = DotProduct / (||Q||*||Di||), nilainya sama dengan dot product vektor L2",
            ),
            (
                "Persentase, Rank & Keputusan (H6:J6)",
                '=F6  |  =RANK(F6,$F$6:$F$10,0)  |  =IF(I6<=3,"Direkomendasikan",...)',
                "Format persen, peringkat skor tertinggi (order=0), dan penentuan Top-3",
            ),
        ],
    )

    _draw_formula_guide(
        ws3,
        r_csec,
        12,
        "KETERANGAN RUMUS — TABEL 2 (KONTRIBUSI BOBOT PER TERM)",
        [
            (
                "Referensi Term (B14)",
                f"='2_Perhitungan_TF_IDF'!B{n_start}",
                "Mengambil nama term dari Tabel 3 Sheet 2",
            ),
            (
                "Kontribusi per Term (C14:G14)",
                f"='2_Perhitungan_TF_IDF'!$H{n_start}*'2_Perhitungan_TF_IDF'!C{n_start}",
                "Kontribusi tiap kata = W_norm(t, Q) * W_norm(t, Di)",
            ),
            (
                f"Total Kontribusi (C{c_total_row}:G{c_total_row})",
                f"=SUM(C14:C{c_end})",
                "Jumlah seluruh kontribusi kata (= sama persis dengan skor Cosine Similarity)",
            ),
        ],
    )
    ws3.freeze_panes = "A6"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_path)


def _draw_terminator(ax, cx: float, cy: float, w: float, h: float, text: str) -> None:
    box = patches.FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={h / 2}",
        facecolor="#1E293B",
        edgecolor="#0F172A",
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        color="#FFFFFF",
        fontsize=10.5,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )


def _draw_io(ax, cx: float, cy: float, w: float, h: float, text: str) -> None:
    skew = 0.35
    verts = [
        (cx - w / 2 + skew, cy + h / 2),
        (cx + w / 2 + skew, cy + h / 2),
        (cx + w / 2 - skew, cy - h / 2),
        (cx - w / 2 - skew, cy - h / 2),
    ]
    poly = patches.Polygon(
        verts,
        closed=True,
        facecolor="#EFF6FF",
        edgecolor="#2563EB",
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(poly)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        color="#0F172A",
        fontsize=9.3,
        fontweight="medium",
        family="sans-serif",
        zorder=4,
    )


def _draw_process(ax, cx: float, cy: float, w: float, h: float, text: str) -> None:
    rect = patches.Rectangle(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        facecolor="#F8FAFC",
        edgecolor="#334155",
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(rect)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        color="#0F172A",
        fontsize=9.3,
        fontweight="medium",
        family="sans-serif",
        zorder=4,
    )


def _draw_decision(ax, cx: float, cy: float, w: float, h: float, text: str) -> None:
    verts = [
        (cx, cy + h / 2),
        (cx + w / 2, cy),
        (cx, cy - h / 2),
        (cx - w / 2, cy),
    ]
    diamond = patches.Polygon(
        verts,
        closed=True,
        facecolor="#FEF3C7",
        edgecolor="#D97706",
        linewidth=1.5,
        zorder=3,
    )
    ax.add_patch(diamond)
    ax.text(
        cx,
        cy,
        text,
        ha="center",
        va="center",
        color="#78350F",
        fontsize=9.5,
        fontweight="bold",
        family="sans-serif",
        zorder=4,
    )


def _draw_arrow(ax, pts: list[tuple[float, float]]) -> None:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color="#475569", linewidth=1.4, zorder=2)
    ax.annotate(
        "",
        xy=pts[-1],
        xytext=pts[-2],
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color="#475569", lw=1.4),
        zorder=2,
    )


def build_flowchart_diagrams(png_path: Path, svg_path: Path, md_path: Path) -> None:
    """Bangun flowchart ANSI/ISO resolusi tinggi (PNG & SVG) serta versi Mermaid Markdown."""
    from PIL import Image

    fig, ax = plt.subplots(figsize=(10.5, 14.5), facecolor="#FFFFFF")
    ax.set_xlim(0, 10.5)
    ax.set_ylim(-1.1, 14.3)
    ax.axis("off")

    cx = 5.25
    ax.text(
        cx,
        13.92,
        "FLOWCHART SISTEM REKOMENDASI LOWONGAN KERJA INDONESIA (TF-IDF + COSINE SIMILARITY)",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        family="sans-serif",
    )

    _draw_terminator(ax, cx, 13.20, 2.2, 0.54, "MULAI")
    _draw_io(
        ax,
        cx,
        12.18,
        6.6,
        0.68,
        "Input Dataset Publik Lowongan Kerja Glints Indonesia\n(glints_jobs_indonesia.csv : 5.000 Lowongan)",
    )
    _draw_process(
        ax,
        cx,
        11.06,
        6.4,
        0.70,
        "Ekstraksi Teks Deskripsi & Kualifikasi Lowongan\n(Kolom description)",
    )
    _draw_process(
        ax,
        cx,
        9.92,
        6.8,
        0.74,
        "Text Preprocessing Korpus Bahasa Indonesia\nCase Folding, Tokenisasi, Stopword Removal, Stemming Sastrawi",
    )
    _draw_process(
        ax,
        cx,
        8.76,
        6.4,
        0.72,
        "Pembentukan Matriks Sparse TF-IDF (Unigram & Bigram)\ndan Normalisasi Vektor L2",
    )
    _draw_io(
        ax,
        cx,
        7.62,
        6.6,
        0.68,
        "Input Keahlian / Pengalaman / Posisi yang Dicari Pengguna\n(Teks Bahasa Indonesia)",
    )
    _draw_process(
        ax,
        cx,
        6.46,
        6.6,
        0.74,
        "Text Preprocessing & Transformasi Query ke Vektor TF-IDF\n(Menggunakan Kosakata & IDF Korpus)",
    )
    _draw_process(
        ax,
        cx,
        5.30,
        6.6,
        0.74,
        "Perhitungan Cosine Similarity antara Vektor Query\ndan Seluruh Vektor Deskripsi Lowongan",
    )
    _draw_process(
        ax,
        cx,
        4.16,
        6.2,
        0.66,
        "Pengurutan Skor Kemiripan Menurun (Top-K)",
    )
    _draw_io(
        ax,
        cx,
        3.04,
        6.8,
        0.66,
        "Tampilkan Rekomendasi Lowongan, Perusahaan, Lokasi, & Skor (%)",
    )
    _draw_terminator(ax, cx, 2.02, 2.2, 0.52, "SELESAI")

    y_edges = [
        (12.93, 12.52),
        (11.84, 11.41),
        (10.71, 10.29),
        (9.55, 9.12),
        (8.40, 7.96),
        (7.28, 6.83),
        (6.09, 5.67),
        (4.93, 4.49),
        (3.83, 3.37),
        (2.71, 2.28),
    ]
    for y_top, y_bot in y_edges:
        _draw_arrow(ax, [(cx, y_top), (cx, y_bot)])

    # Legenda simbol horizontal rapi di bawah SELESAI
    leg_box = patches.Rectangle(
        (0.95, 0.85),
        8.6,
        0.62,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        linewidth=1.0,
        zorder=2,
    )
    ax.add_patch(leg_box)
    ax.text(
        1.85,
        1.16,
        "Keterangan Simbol:",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#334155",
    )
    legend_items = [
        (3.05, "#1E293B", "#0F172A", "Terminator"),
        (4.95, "#EFF6FF", "#2563EB", "Input / Output"),
        (6.95, "#F8FAFC", "#334155", "Proses Komputasi"),
    ]
    for lx, fc, ec, lbl in legend_items:
        swatch = patches.Rectangle(
            (lx, 1.08), 0.24, 0.16, facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=3
        )
        ax.add_patch(swatch)
        ax.text(
            lx + 0.34,
            1.16,
            lbl,
            ha="left",
            va="center",
            fontsize=8.5,
            color="#334155",
            zorder=3,
        )

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=220, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.25)
    fig.savefig(svg_path, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)

    with Image.open(png_path) as im:
        im.convert("RGB").save(png_path, format="PNG", optimize=True)

    mermaid_md = """# Flowchart Sistem Rekomendasi Lowongan Kerja Indonesia (TF-IDF + Cosine Similarity)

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
"""
    md_path.write_text(mermaid_md, encoding="utf-8")


def main() -> None:
    xlsx_out = ROOT_DIR / "simulasi_perhitungan_nlp.xlsx"
    png_out = ROOT_DIR / "docs" / "flowchart_sistem.png"
    svg_out = ROOT_DIR / "docs" / "flowchart_sistem.svg"
    md_out = ROOT_DIR / "docs" / "FLOWCHART.md"

    build_excel_simulation(xlsx_out)
    build_flowchart_diagrams(png_out, svg_out, md_out)
    print(f"Generated: {xlsx_out}")
    print(f"Generated: {png_out}")
    print(f"Generated: {svg_out}")
    print(f"Generated: {md_out}")


if __name__ == "__main__":
    main()
