from __future__ import annotations

import math
from pathlib import Path
import re
import sys

import nbformat
import numpy as np
from openpyxl import load_workbook

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app import app as flask_app
from nlp_engine import IndonesianJobRecommender, compute_simulation_python

# Rentang Unicode emoji umum untuk memastikan tidak ada emoji di aset proyek
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F02F]"
)


def _col_to_idx(col_str: str) -> int:
    idx = 0
    for ch in col_str:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx


def _parse_cell_ref(ref: str) -> tuple[str | None, int, int]:
    ref_clean = ref.strip()
    sheet = None
    if "!" in ref_clean:
        s_part, ref_clean = ref_clean.split("!", 1)
        sheet = s_part.strip("'")
    m = re.fullmatch(r"\$?([A-Za-z]+)\$?(\d+)", ref_clean)
    if not m:
        raise ValueError(f"Referensi sel tidak valid: {ref}")
    return sheet, int(m.group(2)), _col_to_idx(m.group(1))


class WorkbookEvaluator:
    """Evaluator ringan untuk memverifikasi keakuratan rumus Excel terhadap Python."""

    def __init__(self, wb) -> None:
        self.wb = wb
        self.cache: dict[tuple[str, int, int], object] = {}

    def get_range(self, default_sheet: str, rng_str: str) -> list[object]:
        rng_clean = rng_str.strip()
        if ":" not in rng_clean:
            sh, r, c = _parse_cell_ref(rng_clean)
            return [self.eval_cell(sh or default_sheet, r, c)]
        left, right = rng_clean.split(":", 1)
        sh_l, r1, c1 = _parse_cell_ref(left)
        sh_r, r2, c2 = _parse_cell_ref(right)
        sheet = sh_l or sh_r or default_sheet
        vals = []
        for r in range(min(r1, r2), max(r1, r2) + 1):
            for c in range(min(c1, c2), max(c1, c2) + 1):
                vals.append(self.eval_cell(sheet, r, c))
        return vals

    def _split_args(self, args_str: str) -> list[str]:
        args: list[str] = []
        depth = 0
        in_quote = False
        buf: list[str] = []
        for ch in args_str:
            if ch == '"':
                in_quote = not in_quote
                buf.append(ch)
            elif not in_quote:
                if ch == "(":
                    depth += 1
                    buf.append(ch)
                elif ch == ")":
                    depth -= 1
                    buf.append(ch)
                elif ch == "," and depth == 0:
                    args.append("".join(buf).strip())
                    buf = []
                else:
                    buf.append(ch)
            else:
                buf.append(ch)
        if buf:
            args.append("".join(buf).strip())
        return args

    def _eval_expr(self, sheet: str, expr: str) -> object:
        expr = expr.strip()
        if expr.startswith('"') and expr.endswith('"'):
            return expr[1:-1]

        # Cek fungsi atas-level: NAMA(argumen)
        m_func = re.fullmatch(r"([A-Z]+)\((.*)\)", expr)
        if m_func:
            fname, arg_body = m_func.group(1), m_func.group(2)
            # Pastikan tanda kurung terluar benar-benar pasangan fungsi ini
            depth = 0
            balanced_outer = True
            for i, ch in enumerate(expr):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and i < len(expr) - 1:
                        balanced_outer = False
                        break
            if balanced_outer:
                args = self._split_args(arg_body)
                if fname == "COUNTA":
                    vals = self.get_range(sheet, args[0])
                    return sum(1 for v in vals if v not in (None, ""))
                if fname == "COUNTIF":
                    vals = self.get_range(sheet, args[0])
                    crit = args[1].strip()
                    if crit.startswith('"') and crit.endswith('"'):
                        crit_val = crit[1:-1]
                        if crit_val.startswith(">"):
                            thr = float(crit_val[1:])
                            return sum(1 for v in vals if isinstance(v, (int, float)) and v > thr)
                        return sum(1 for v in vals if str(v) == crit_val)
                    target = self._eval_expr(sheet, crit)
                    return sum(1 for v in vals if v == target)
                if fname == "LN":
                    return math.log(float(self._eval_expr(sheet, args[0])))
                if fname == "SQRT":
                    return math.sqrt(float(self._eval_expr(sheet, args[0])))
                if fname == "SUMSQ":
                    vals = self.get_range(sheet, args[0])
                    return sum(float(v) ** 2 for v in vals if isinstance(v, (int, float)))
                if fname == "SUM":
                    vals = self.get_range(sheet, args[0])
                    return sum(float(v) for v in vals if isinstance(v, (int, float)))
                if fname == "SUMPRODUCT":
                    arrs = [
                        [float(v) for v in self.get_range(sheet, a)]
                        for a in args
                    ]
                    return sum(math.prod(items) for items in zip(*arrs))
                if fname == "RANK":
                    num = float(self._eval_expr(sheet, args[0]))
                    ref_vals = [float(v) for v in self.get_range(sheet, args[1])]
                    order = int(float(self._eval_expr(sheet, args[2]))) if len(args) > 2 else 0
                    if order == 0:
                        return 1 + sum(1 for v in ref_vals if v > num)
                    return 1 + sum(1 for v in ref_vals if v < num)
                if fname == "IF":
                    cond_str = args[0]
                    cond_val = False
                    for op in ("<=", ">=", "<>", "=", "<", ">"):
                        if op in cond_str:
                            l_s, r_s = cond_str.split(op, 1)
                            lv = self._eval_expr(sheet, l_s)
                            rv = self._eval_expr(sheet, r_s)
                            if op == "<=":
                                cond_val = lv <= rv
                            elif op == ">=":
                                cond_val = lv >= rv
                            elif op == "<>":
                                cond_val = lv != rv
                            elif op == "=":
                                cond_val = lv == rv
                            elif op == "<":
                                cond_val = lv < rv
                            elif op == ">":
                                cond_val = lv > rv
                            break
                    return self._eval_expr(sheet, args[1] if cond_val else args[2])

        # Ganti referensi sel tunggal di dalam ekspresi aritmatika
        ref_pat = re.compile(r"(?:'[^']+'!)?\$?[A-Za-z]+\$?\d+")

        def _repl_ref(m: re.Match) -> str:
            sh, r, c = _parse_cell_ref(m.group(0))
            val = self.eval_cell(sh or sheet, r, c)
            if isinstance(val, str):
                return repr(val)
            return repr(0 if val is None else val)

        replaced = ref_pat.sub(_repl_ref, expr)
        # Evaluasi ekspresi matematika aman
        return eval(replaced, {"__builtins__": {}}, {"LN": math.log, "SQRT": math.sqrt})

    def eval_cell(self, sheet: str, row: int, col: int) -> object:
        key = (sheet, row, col)
        if key in self.cache:
            return self.cache[key]
        raw = self.wb[sheet].cell(row=row, column=col).value
        if isinstance(raw, str) and raw.startswith("="):
            val = self._eval_expr(sheet, raw[1:])
        else:
            val = raw
        self.cache[key] = val
        return val


def test_nlp_engine() -> None:
    engine = IndonesianJobRecommender(ROOT_DIR / "data" / "glints_jobs_indonesia.csv")
    engine_fresh = IndonesianJobRecommender(
        ROOT_DIR / "data" / "glints_jobs_indonesia.csv",
        model_path=None,
        rebuild=True,
    )
    stats = engine.stats
    print(
        f"[1] Engine loaded: docs={stats['num_docs']}, vocab={stats['vocab_size']}, "
        f"build={stats['build_time_sec']}s, sparse={stats['sparse_mem_mb']}MB "
        f"(hemat {stats['mem_saving_pct']}%)"
    )
    assert stats["num_docs"] == 5000
    assert stats["build_time_sec"] < 25.0

    q_check = "perawat lulusan keperawatan memiliki str aktif berpengalaman di rumah sakit"
    q1 = engine.recommend_by_query(q_check, top_k=5)
    q1_fresh = engine_fresh.recommend_by_query(q_check, top_k=5)
    assert q1["latency_ms"] < 100.0
    titles_q1 = [r["title"] for r in q1["results"]]
    titles_q1_fresh = [r["title"] for r in q1_fresh["results"]]
    assert titles_q1 == titles_q1_fresh, "Model joblib dan rebuild CSV berbeda!"
    assert any("perawat" in t.lower() or "nurse" in t.lower() for t in titles_q1), (
        f"Expected Perawat job in {titles_q1}"
    )

    q2 = engine.recommend_by_query(
        "menguasai administrasi perkantoran microsoft excel data entry dan laporan keuangan",
        top_k=5,
    )
    cats_q2 = [r["category"] for r in q2["results"]]
    assert len(q2["results"]) == 5
    assert any(
        "admin" in r["title"].lower() or "keuangan" in r["title"].lower() or "finance" in r["title"].lower()
        for r in q2["results"]
    ), f"Expected Admin/Keuangan job in {[r['title'] for r in q2['results']]}"

    q3 = engine.recommend_by_query(
        "mengantar pengiriman barang logistik memiliki sim aktif jujur dan teliti",
        top_k=5,
    )
    titles_q3 = [r["title"] for r in q3["results"]]
    assert any(
        "supir" in t.lower() or "driver" in t.lower() or "kurir" in t.lower()
        for t in titles_q3
    ), f"Expected Supir/Driver/Kurir in {titles_q3}"

    # Edge cases
    empty_out = engine.recommend_by_query("   ")
    assert empty_out["results"] == []
    oov_out = engine.recommend_by_query("xqzvblarg zzzqqq")
    assert oov_out["results"] == []
    print("[1] NLP Engine quality & edge-case checks: PASS")


def test_excel_formulas() -> None:
    xlsx_path = ROOT_DIR / "simulasi_perhitungan_nlp.xlsx"
    assert xlsx_path.exists(), "simulasi_perhitungan_nlp.xlsx belum dibuat"
    wb = load_workbook(xlsx_path, data_only=False)
    assert wb.sheetnames == [
        "1_Data_dan_Preprocessing",
        "2_Perhitungan_TF_IDF",
        "3_Cosine_Similarity_Ranking",
    ]

    sim = compute_simulation_python()
    n_terms = len(sim["vocab"])
    ev = WorkbookEvaluator(wb)

    ws2 = wb["2_Perhitungan_TF_IDF"]
    assert str(ws2["C3"].value).startswith("=")
    assert ev.eval_cell("2_Perhitungan_TF_IDF", 3, 3) == 5

    tf_start = 7
    w_start = tf_start + n_terms + 3
    norm_row = w_start + n_terms
    n_start = norm_row + 4
    n_verify_row = n_start + n_terms

    max_diff = 0.0
    for i in range(n_terms):
        # Cek semua rumus TF, DF, IDF
        for col in range(3, 11):
            raw_val = ws2.cell(row=tf_start + i, column=col).value
            assert isinstance(raw_val, str) and raw_val.startswith("=")
        for c_idx in range(6):
            excel_tf = ev.eval_cell("2_Perhitungan_TF_IDF", tf_start + i, 3 + c_idx)
            assert excel_tf == int(sim["tf_matrix"][i, c_idx])
        excel_df = ev.eval_cell("2_Perhitungan_TF_IDF", tf_start + i, 9)
        assert excel_df == int(sim["df_arr"][i])
        excel_idf = float(ev.eval_cell("2_Perhitungan_TF_IDF", tf_start + i, 10))
        max_diff = max(max_diff, abs(excel_idf - float(sim["idf_arr"][i])))

        # Cek W mentah & W_norm
        for c_idx in range(6):
            raw_w = ws2.cell(row=w_start + i, column=3 + c_idx).value
            raw_n = ws2.cell(row=n_start + i, column=3 + c_idx).value
            assert isinstance(raw_w, str) and raw_w.startswith("=")
            assert isinstance(raw_n, str) and raw_n.startswith("=")
            ex_w = float(ev.eval_cell("2_Perhitungan_TF_IDF", w_start + i, 3 + c_idx))
            ex_n = float(ev.eval_cell("2_Perhitungan_TF_IDF", n_start + i, 3 + c_idx))
            max_diff = max(max_diff, abs(ex_w - float(sim["raw_tfidf"][i, c_idx])))
            max_diff = max(max_diff, abs(ex_n - float(sim["norm_tfidf"][i, c_idx])))

    for c_idx in range(6):
        ex_norm = float(ev.eval_cell("2_Perhitungan_TF_IDF", norm_row, 3 + c_idx))
        ex_vnorm = float(ev.eval_cell("2_Perhitungan_TF_IDF", n_verify_row, 3 + c_idx))
        max_diff = max(max_diff, abs(ex_norm - float(sim["norms"][c_idx])))
        max_diff = max(max_diff, abs(ex_vnorm - 1.0))

    ws3 = wb["3_Cosine_Similarity_Ranking"]
    for d_idx in range(5):
        r = 6 + d_idx
        for col in range(1, 11):
            raw_s3 = ws3.cell(row=r, column=col).value
            assert isinstance(raw_s3, str) and raw_s3.startswith("=")
        ex_dot = float(ev.eval_cell("3_Cosine_Similarity_Ranking", r, 3))
        ex_cos = float(ev.eval_cell("3_Cosine_Similarity_Ranking", r, 6))
        ex_ver = float(ev.eval_cell("3_Cosine_Similarity_Ranking", r, 7))
        ex_rank = int(ev.eval_cell("3_Cosine_Similarity_Ranking", r, 9))
        max_diff = max(max_diff, abs(ex_dot - float(sim["dot_raw"][d_idx])))
        max_diff = max(max_diff, abs(ex_cos - float(sim["cos_sims"][d_idx])))
        max_diff = max(max_diff, abs(ex_ver - float(sim["cos_sims"][d_idx])))
        assert ex_rank == sim["ranks"][d_idx]

    c_total_row = 14 + n_terms
    for d_idx in range(5):
        ex_ctotal = float(ev.eval_cell("3_Cosine_Similarity_Ranking", c_total_row, 3 + d_idx))
        max_diff = max(max_diff, abs(ex_ctotal - float(sim["cos_sims"][d_idx])))

    # Cek keberadaan panel keterangan rumus di samping tabel Sheet 2 dan Sheet 3
    assert str(ws2["L5"].value).startswith("KETERANGAN RUMUS")
    assert str(ws2[f"L{w_start - 2}"].value).startswith("KETERANGAN RUMUS")
    assert str(ws2[f"L{n_start - 2}"].value).startswith("KETERANGAN RUMUS")
    assert ws2["M7"].data_type == "s" and ws2["M7"].quotePrefix is True
    assert str(ws3["L4"].value).startswith("KETERANGAN RUMUS")
    assert str(ws3["L12"].value).startswith("KETERANGAN RUMUS")
    assert ws3["M7"].data_type == "s" and ws3["M7"].quotePrefix is True

    assert max_diff < 1e-9, f"Selisih Excel vs Python terlalu besar: {max_diff}"
    print(f"[2] Excel formulas vs scikit-learn verification: PASS (max_diff={max_diff:.2e})")


def test_no_emojis_and_artifacts_exist() -> None:
    for rel in [
        "data/glints_jobs_indonesia.csv",
        "models/tfidf_recommender.joblib",
        "pemodelan_tfidf.ipynb",
        "simulasi_perhitungan_nlp.xlsx",
        "Penjelasan_Detail_Kode_NLP.pdf",
        "docs/flowchart_sistem.png",
        "docs/flowchart_sistem.svg",
        "docs/FLOWCHART.md",
        "README.md",
        "app.py",
        "nlp_engine.py",
    ]:
        p = ROOT_DIR / rel
        assert p.exists(), f"File wajib tidak ditemukan: {p}"

    text_files = [
        ROOT_DIR / "app.py",
        ROOT_DIR / "templates" / "index.html",
        ROOT_DIR / "static" / "style.css",
        ROOT_DIR / "static" / "app.js",
        ROOT_DIR / "nlp_engine.py",
        ROOT_DIR / "scripts" / "generate_artifacts.py",
        ROOT_DIR / "scripts" / "build_notebook.py",
        ROOT_DIR / "scripts" / "generate_pdf_guide.py",
        ROOT_DIR / "README.md",
        ROOT_DIR / "docs" / "FLOWCHART.md",
    ]
    for tf in text_files:
        assert tf.exists(), f"File teks wajib tidak ditemukan: {tf}"
        content = tf.read_text(encoding="utf-8")
        found = EMOJI_RE.findall(content)
        assert not found, f"Ditemukan karakter emoji di {tf}: {found}"

    nb = nbformat.read(ROOT_DIR / "pemodelan_tfidf.ipynb", as_version=4)
    for idx, cell in enumerate(nb.cells):
        found_nb = EMOJI_RE.findall(cell.source)
        assert not found_nb, f"Ditemukan emoji pada cell {idx} notebook: {found_nb}"
        if cell.cell_type == "code":
            assert cell.execution_count is not None, f"Cell kode {idx} belum dieksekusi"
            for out in cell.get("outputs", []):
                assert out.get("output_type") != "error", f"Error pada cell {idx}: {out}"

    print("[3] Artifact presence, notebook execution & zero-emoji check: PASS")


def test_web_ui() -> None:
    client = flask_app.test_client()

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert b"Cari Lowongan Kerja Indonesia" in r_home.data

    r_query = client.post(
        "/api/recommend",
        json={"query": "menguasai microsoft excel administrasi keuangan dan pembukuan"},
    )
    assert r_query.status_code == 200
    q_data = r_query.get_json()
    assert len(q_data["results"]) > 0

    r_empty = client.post("/api/recommend", json={"query": "   "})
    assert r_empty.status_code == 200
    assert r_empty.get_json()["results"] == []
    print("[4] Flask Web App endpoints & UI verification: PASS")


if __name__ == "__main__":
    test_nlp_engine()
    test_excel_formulas()
    test_no_emojis_and_artifacts_exist()
    test_web_ui()
    print("\nALL VERIFICATIONS PASSED")
