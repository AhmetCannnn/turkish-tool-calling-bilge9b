"""BİLGE 216: the five manuscript figures in one design language.
Reads recorded results from veri/ (no experiment is run) and checks them
against the values reported in the manuscript before drawing.
Figure 7 (F5) shows six repetition penalties since release v1.1; run extra_analysis.py first (it writes veri/s6_penalty_sweep.csv).
Output: output/F1..F5_{TR,EN}.{pdf,svg,png} and BILGE_216_Sekiller_{TR,EN}.pdf
Python 3.10+, reportlab 4.4.10, PyMuPDF 1.26.6."""
import csv, json, math, os
from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
import pymupdf as pdf

os.chdir(Path(__file__).resolve().parent)
OUT = Path("output"); OUT.mkdir(exist_ok=True)
for tag, f in zip("sbhm", ["DMSans_400Regular", "DMSans_700Bold", "Lora_700Bold", "DMMono_400Regular"]):
    fm.registerFont(TTFont(tag, f"fonts/{f}.ttf"))

# ---------------------------------------------------------------- palette (one meaning per colour)
INK, MUTED, GRID, RULE = "#1D2B33", "#5E6E76", "#E4EAEA", "#B9C6C8"
PETROL, PETROL_L = "#1F6F6B", "#D5E8E6"      # hybrid / after retry / correct
PEACH, PEACH_D = "#E9A47E", "#B5643F"        # baseline / first attempt / valid-but-incorrect
LAV, LAV_D = "#8C83B9", "#625A92"            # memory / schema-invalid
W = 1200                                     # drawing units; 0.4 pt each -> 480 pt wide

# ---------------------------------------------------------------- data (read, then checked)
def rows(name):
    with open(f"veri/{name}", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))
s1 = rows("s1_bootstrap_differences.csv"); s4 = {r["condition"]: r for r in rows("s4_first_attempt_accuracy.csv")}
s3 = {r["condition"]: r for r in rows("s3_validity_first_vs_final.csv")}; s5 = rows("s5_selection_errors_by_tool.csv")
rec = json.load(open("veri/figure_inputs_from_results.json", encoding="utf-8"))["precisions"]

PREC = ["bf16", "int8", "nf4"]
pairs = []
for p in PREC:
    r = next(x for x in s1 if x["task"] == "selection" and x["a"] == f"{p}_baseline" and x["b"] == f"{p}_hybrid")
    pairs.append((p.upper(), int(r["only_a_correct"]), int(r["only_b_correct"])))
assert pairs == [("BF16", 14, 68), ("INT8", 17, 71), ("NF4", 15, 71)], pairs

def sel(cond):
    return {r["expected_tool"]: int(r["correct"]) for r in s5 if r["condition"] == cond and r["expected_tool"] != "ALL"}
base, hyb = sel("nf4_baseline"), sel("nf4_hybrid")
assert len(base) == 11 and base["calculate"] == 22 and hyb["calculate"] == 15 and sum(hyb.values()) == 290 and sum(base.values()) == 234

lat = {p: rec[p] for p in PREC}
assert [round(lat[p]["peak_vram_gib"], 2) for p in PREC] == [17.00, 10.05, 6.61]
assert [round(lat[p]["mean_latency_s"], 2) for p in PREC] == [4.66, 11.51, 4.29]
assert [round(lat[p]["median_latency_s"], 2) for p in PREC] == [2.76, 6.61, 2.82]
assert [round(lat[p]["p95_latency_s"], 2) for p in PREC] == [21.74, 55.65, 21.65]
assert [lat[p]["semantic_correct"] for p in PREC] == [172, 170, 171]

retry = [(k, int(s4[c]["first_semantic_correct"]), int(s4[c]["final_semantic_correct"]))
         for k, c in [("A0", "nf4_hybrid_few_shot"), ("A5", "nf4_A5_zero_shot"), ("A6", "nf4_A6_no_json_stopping"), ("A10", "nf4_A10_penalty_1.1")]]
assert retry == [("A0", 158, 171), ("A5", 100, 165), ("A6", 38, 167), ("A10", 0, 14)], retry

s6 = rows("s6_penalty_sweep.csv")          # written by extra_analysis.py from results/ablation and results/extra (release v1.1)
waffle = [(float(r["penalty"]), int(r["semantic_correct"]), int(r["final_schema_valid"]), int(r["first_schema_valid"])) for r in s6]
assert waffle == [(1.0, 171, 220, 173), (1.01, 162, 220, 122), (1.02, 112, 219, 65), (1.05, 14, 211, 0), (1.1, 14, 214, 0), (1.2, 14, 214, 0)], waffle
for (pen, cor, val, _), k, c in [(waffle[0], "nf4_hybrid_few_shot", "nf4_hybrid"), (waffle[4], "nf4_A10_penalty_1.1", "nf4_A10_penalty_1.1")]:
    assert (cor, val) == (int(s4[k]["final_semantic_correct"]), int(s3[c]["final_schema_valid"])), pen   # same values as the A0/A10 report tables

# ---------------------------------------------------------------- drawing helpers (y measured from top)
def start(key, h):
    global c, H, name
    H, name = h, OUT / key
    c = Canvas(str(name) + ".pdf", pagesize=(W * .4, h * .4), invariant=1)
    c.setTitle("BİLGE-9B · " + key); c.scale(.4, .4); c.setLineCap(1); c.setLineJoin(1)
    c.setFillColor(HexColor("#FFFFFF")); c.rect(0, 0, W, h, fill=1, stroke=0)

def end():
    c.showPage(); c.save()
    with pdf.open(str(name) + ".pdf") as d:
        pg = d[0]
        pg.get_pixmap(matrix=pdf.Matrix(7.5, 7.5)).save(str(name) + ".png")
        Path(str(name) + ".svg").write_text(pg.get_svg_image(text_as_path=True), encoding="utf8")

def txt(x, y, v, size=24, font="s", col=INK, align="l"):
    w = fm.stringWidth(v, font, size); x -= w * {"l": 0, "c": .5, "r": 1}[align]
    assert -0.5 <= x and x + w <= W + 0.5, (v, x, x + w)
    c.setFont(font, size); c.setFillColor(HexColor(col)); c.drawString(x, H - y, v)
    return x + w

def line(x1, y1, x2, y2, col, w=1.5):
    c.setStrokeColor(HexColor(col)); c.setLineWidth(w); c.line(x1, H - y1, x2, H - y2)

def box(x, y, w, h, col, r=0):
    c.setFillColor(HexColor(col)); c.roundRect(x, H - y - h, w, h, r, fill=1, stroke=0)

def dot(x, y, r, col, ring=False):
    if ring:
        c.setStrokeColor(HexColor(col)); c.setFillColor(HexColor("#FFFFFF")); c.setLineWidth(3.2); c.circle(x, H - y, r, fill=1, stroke=1)
    else:
        c.setFillColor(HexColor(col)); c.circle(x, H - y, r, fill=1, stroke=0)

def diamond(x, y, r, col):
    p = c.beginPath(); p.moveTo(x, H - y - r); p.lineTo(x + r, H - y); p.lineTo(x, H - y + r); p.lineTo(x - r, H - y); p.close()
    c.setFillColor(HexColor(col)); c.drawPath(p, fill=1, stroke=0)

def pair(xr, y, a, b, size=22, col=MUTED):
    """right-aligned 'a -> b' with a drawn arrow (no font glyph needed)."""
    wb = fm.stringWidth(str(b), "s", size); wa = fm.stringWidth(str(a), "s", size)
    txt(xr, y, str(b), size, "s", col, "r")
    ax1 = xr - wb - 10; ax0 = ax1 - 24; ym = y - size * .33
    line(ax0, ym, ax1, ym, col, 2.2)
    c.setFillColor(HexColor(col)); pth = c.beginPath(); pth.moveTo(ax1 + 2, H - ym); pth.lineTo(ax1 - 6, H - ym - 5); pth.lineTo(ax1 - 6, H - ym + 5); pth.close(); c.drawPath(pth, fill=1, stroke=0)
    txt(ax0 - 10, y, str(a), size, "s", col, "r")

def title(v):
    txt(W / 2, 62, v, 40, "h", INK, "c")

def legend(items, y):
    """items: (label, kind, colour); kind in dot/diamond/ring/square/tick. Centred row."""
    widths = [fm.stringWidth(l, "s", 23) + 30 for l, _, _ in items]
    x = (W - sum(widths) - 50 * (len(items) - 1)) / 2
    for (l, kind, col), w in zip(items, widths):
        cx = x + 9
        if kind == "dot": dot(cx, y - 8, 9, col)
        elif kind == "ring": dot(cx, y - 8, 8, col, ring=True)
        elif kind == "diamond": diamond(cx, y - 8, 11, col)
        elif kind == "square": box(cx - 9, y - 17, 18, 18, col, 4)
        elif kind == "tick": line(cx, y - 19, cx, y + 3, col, 3.2)
        txt(x + 30, y, l, 23, "s", INK); x += w + 50

def axis(x0, x1, y, ticks, X, lab, labsize=23):
    for v, s in ticks:
        txt(X(v), y, s, 22, "s", MUTED, "c")
    txt((x0 + x1) / 2, y + 38, lab, labsize, "s", MUTED, "c")

# ---------------------------------------------------------------- figures
for lang in ("TR", "EN"):
    t = lambda tr, en: tr if lang == "TR" else en
    num = lambda x, d=2: f"{x:.{d}f}".replace(".", t(",", "."))

    # F1 — net gain in tool selection
    start(f"F1_{lang}", 450)
    title(t("Araç seçiminde net kazanım", "Net gain in tool selection"))
    x0 = 400
    txt(x0 - 24, 145, t("Yalnız temel doğru", "Baseline only"), 23, "b", PEACH_D, "r")
    txt(x0 + 24, 145, t("Yalnız hibrit doğru", "Hybrid only"), 23, "b", PETROL)
    txt(1125, 145, t("Net", "Net"), 23, "b", INK, "c")
    line(x0, 172, x0, 420, RULE, 1.6)
    for i, (m, lo, wi) in enumerate(pairs):
        y = 215 + i * 90
        txt(60, y + 9, m, 27, "b")
        for sign, n, col in [(-1, lo, PEACH), (1, wi, PETROL)]:
            for j in range(n):
                box(x0 + sign * (18 + 8 * j) - 2.6, y - 19, 5.2, 38, col, 2.6)
            end_x = x0 + sign * (18 + 8 * (n - 1))
            txt(end_x + sign * 16, y + 8, str(n), 24, "b", PEACH_D if sign < 0 else PETROL, "l" if sign > 0 else "r")
        txt(1125, y + 12, f"+{wi - lo}", 34, "h", INK, "c")
    end()

    # F2 — NF4 correct selections per class
    names = {"convert_unit": ("Birim dönüşümü", "Unit conversion"), "extract_information": ("Bilgi çıkarımı", "Information extraction"),
             "summarize": ("Özetleme", "Summarization"), "no_tool": ("Araç gerekmiyor", "No tool"), "translate": ("Çeviri", "Translation"),
             "get_current_time": ("Yerel saat", "Local time"), "send_email": ("E-posta", "Email"), "convert_currency": ("Döviz dönüşümü", "Currency conversion"),
             "search_web": ("Web araması", "Web search"), "get_weather": ("Hava durumu", "Weather"), "calculate": ("Aritmetik", "Arithmetic")}
    order = sorted(names, key=lambda k: (-(hyb[k] - base[k]), -hyb[k]))
    start(f"F2_{lang}", 660)
    title(t("NF4’te sınıf bazında doğru seçim", "Correct NF4 selections by class"))
    legend([(t("Temel", "Baseline"), "dot", PEACH), (t("Hibrit", "Hybrid"), "diamond", PETROL)], 132)
    X = lambda v: 370 + v * 21.0
    top, step = 185, 37
    for v in (0, 10, 20, 30):
        line(X(v), top - 20, X(v), top + step * 10 + 20, GRID, 1.5)
    for i, k in enumerate(order):
        y = top + i * step; b, h_ = base[k], hyb[k]
        txt(340, y + 8, t(*names[k]), 23, "s", INK, "r")
        line(X(b), y, X(h_), y, PETROL_L if h_ >= b else "#F3D7C8", 7)
        dot(X(b), y, 9, PEACH); diamond(X(h_), y, 11, PETROL)
        pair(1188, y + 8, b, h_)
    axis(X(0), X(30), top + step * 10 + 52, [(v, str(v)) for v in (0, 10, 20, 30)], X, t("Doğru seçim (sınıf başına 30 istek)", "Correct selections (30 requests per class)"))
    end()

    # F3 — memory and latency (median, mean, P95)
    start(f"F3_{lang}", 470)
    title(t("Bellek ve gecikme", "Memory and latency"))
    legend([(t("Medyan", "Median"), "dot", PETROL), (t("Ortalama", "Mean"), "ring", PEACH_D), (t("95. yüzdelik", "95th percentile"), "tick", INK)], 132)
    MX = lambda v: 190 + v * 16.5                       # memory, GiB
    lo_, hi_ = math.log10(1), math.log10(60)
    LX = lambda v: 610 + (math.log10(v) - lo_) / (hi_ - lo_) * 420   # latency, log scale
    txt((MX(0) + MX(18)) / 2, 192, t("Tepe GPU belleği (GiB)", "Peak GPU memory (GiB)"), 23, "b", MUTED, "c")
    txt((LX(1) + LX(60)) / 2, 192, t("Uçtan uca gecikme (sn)", "End-to-end latency (s)"), 23, "b", MUTED, "c")
    for v in (1, 2, 5, 10, 20, 50):
        line(LX(v), 215, LX(v), 425, GRID, 1.5)
        txt(LX(v), 455, str(v), 22, "s", MUTED, "c")
    for i, p in enumerate(PREC):
        y = 250 + i * 68; d = lat[p]
        txt(60, y + 9, p.upper(), 26, "b")
        box(MX(0), y - 14, MX(d["peak_vram_gib"]) - MX(0), 28, LAV, 5)
        txt(MX(d["peak_vram_gib"]) + 12, y + 8, num(d["peak_vram_gib"]), 23, "b", LAV_D)
        line(LX(d["median_latency_s"]), y, LX(d["p95_latency_s"]), y, RULE, 3)
        line(LX(d["p95_latency_s"]), y - 15, LX(d["p95_latency_s"]), y + 15, INK, 3.2)
        dot(LX(d["median_latency_s"]), y, 10, PETROL)
        dot(LX(d["mean_latency_s"]), y, 9, PEACH_D, ring=True)
        txt(1190, y + 8, f"{d['semantic_correct']} " + t("doğru", "correct"), 22, "s", MUTED, "r")
    end()

    # F4 — contribution of the conditional retry
    labs = {"A0": t("A0  Tam sistem", "A0  Full system"), "A5": t("A5  Örneksiz", "A5  No examples"),
            "A6": t("A6  Durdurmasız", "A6  No stopping"), "A10": t("A10  Ceza 1,1", "A10  Penalty 1.1")}
    start(f"F4_{lang}", 430)
    title(t("NF4’te ikinci denemenin katkısı", "Contribution of the retry in NF4"))
    legend([(t("İlk deneme", "First attempt"), "dot", PEACH), (t("Gerekirse ikinci deneme sonrası", "After retry if needed"), "diamond", PETROL)], 132)
    X = lambda v: 360 + v * 2.95
    for v in (0, 55, 110, 165, 220):
        line(X(v), 168, X(v), 340, GRID, 1.5)
    for i, (k, a, b) in enumerate(retry):
        y = 190 + i * 44
        txt(320, y + 8, labs[k], 23, "s", INK, "r")
        line(X(a), y, X(b), y, PETROL_L, 7); dot(X(a), y, 9, PEACH); diamond(X(b), y, 11, PETROL)
        pair(1190, y + 8, a, b)
    axis(X(0), X(220), 372, [(v, str(v)) for v in (0, 55, 110, 165, 220)], X, t("Anlamsal olarak doğru çağrı (220 istek)", "Semantically correct calls (220 requests)"))
    end()

    # F5 — final responses under six repetition penalties (1.0 = A0, 1.1 = A10, the others are the additional runs)
    start(f"F5_{lang}", 760)
    title(t("Tekrar cezası ve nihai yanıtlar", "Repetition penalty and final responses"))
    legend([(t("Doğru", "Correct"), "square", PETROL), (t("Şemaya uygun, yanlış", "Schema-valid, incorrect"), "square", PEACH),
            (t("Şema geçersiz", "Schema-invalid"), "square", LAV)], 132)
    pnum = lambda x: (f"{x:.2f}".rstrip("0") if x != 1.0 else "1.0").replace(".", t(",", "."))
    for j, (pen, cor, val, first) in enumerate(waffle):
        x = [50, 430, 810][j % 3]; y0 = [0, 290][j // 3]
        txt(x, 205 + y0, t("Ceza ", "Penalty ") + pnum(pen), 24, "b")
        txt(x + 340, 205 + y0, f"{cor} " + t("doğru", "correct"), 28, "h", PETROL, "r")
        for n in range(220):
            col = PETROL if n < cor else PEACH if n < val else LAV
            box(x + n % 22 * 15.45, 225 + y0 + n // 22 * 15.45, 12.6, 12.6, col, 3)
        txt(x, 410 + y0, f"{val - cor} " + t("yanlış", "incorrect") + "  ·  " + f"{220 - val} " + t("geçersiz", "invalid"), 22, "s", MUTED)
        txt(x, 440 + y0, t("İlk denemede uygun: ", "Valid on first attempt: ") + str(first), 22, "s", MUTED)
    end()

    with pdf.open() as book:
        for k in range(1, 6):
            with pdf.open(OUT / f"F{k}_{lang}.pdf") as d:
                book.insert_pdf(d)
        book.save(OUT / f"BILGE_216_Sekiller_{lang}.pdf", no_new_id=True)
print("ok: 10 figures + 2 combined PDFs")
