"""BİLGE 216 — six draft figures for review (not placed in the manuscript).
Same design language and helpers as draw.py; reads recorded results from veri/."""
import csv, json, math, random
from pathlib import Path
_src = Path(__file__).with_name("draw.py").read_text(encoding="utf-8")
exec(_src.split("# ---------------------------------------------------------------- figures")[0])

NEUT, NEUT_L = "#536574", "#EEF2F2"
PEACH_L, LAV_L = "#FBE6DA", "#E9E6F3"

def has(ch, font="s"):
    return ord(ch) in fm.getFont(font).face.charToGlyph

def rbox(x, y, w, h, fill, edge=None, r=14, lw=2):
    c.setFillColor(HexColor(fill))
    if edge:
        c.setStrokeColor(HexColor(edge)); c.setLineWidth(lw)
    c.roundRect(x, H - y - h, w, h, r, fill=1, stroke=1 if edge else 0)

def arrow(x1, y1, x2, y2, col=INK, w=2.2, dash=None, head=9):
    c.setStrokeColor(HexColor(col)); c.setLineWidth(w)
    if dash: c.setDash(*dash)
    c.line(x1, H - y1, x2 - (head if x2 > x1 else 0), H - y2); c.setDash()
    a = math.atan2(-(y2 - y1), x2 - x1); p = c.beginPath()
    p.moveTo(x2, H - y2)
    for s in (2.6, -2.6):
        p.lineTo(x2 - head * 1.6 * math.cos(a + s / 6), H - y2 - head * 1.6 * math.sin(a + s / 6))
    p.close(); c.setFillColor(HexColor(col)); c.drawPath(p, fill=1, stroke=0)

def ribbon(x1, ya1, yb1, x2, ya2, yb2, col):
    p = c.beginPath(); m = (x1 + x2) / 2
    p.moveTo(x1, H - ya1); p.curveTo(m, H - ya1, m, H - ya2, x2, H - ya2)
    p.lineTo(x2, H - yb2); p.curveTo(m, H - yb2, m, H - yb1, x1, H - yb1); p.close()
    c.setFillColor(HexColor(col)); c.drawPath(p, fill=1, stroke=0)

# ---- data for the drafts (checked)
e2e = {r["condition"]: r for r in rows("s5_end_to_end_errors_by_tool.csv") if r["expected_tool"] == "ALL"}
flow = {}
for p in PREC:
    r = e2e[f"{p}_hybrid"]; miss, selerr = int(r["retrieval_miss"]), int(r["selection_error"])
    lost = int(r["invalid_json"]) + int(r["invalid_schema"]) + int(r["argument_error"])
    flow[p] = (220, 220 - miss, 220 - miss - selerr, 220 - miss - selerr - lost)
assert flow == {"bf16": (220, 188, 175, 172), "int8": (220, 188, 178, 170), "nf4": (220, 188, 173, 171)}, flow
so = {r["subset"]: r for r in rows("s3_validity_by_selection_outcome.csv") if r["condition"] == "nf4_hybrid"}
cross = {k: (int(so[k]["n"]), int(so[k]["first_schema_valid"])) for k in ("tool_correct", "tool_wrong")}
assert cross == {"tool_correct": (173, 160), "tool_wrong": (47, 13)}, cross

def exact_p(k, n):
    if n == 0: return 1.0
    k = min(k, n - k); return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0] * len(ps); run = 0
    for j, i in enumerate(o): run = max(run, min(1, (len(ps) - j) * ps[i])); adj[i] = run
    return adj
abl = []
for task, keys in (("selection", ["A1", "A2", "A3", "A4", "A9"]), ("end_to_end", ["A5", "A6", "A7", "A8", "A10"])):
    rs = [next(x for x in s1 if x["task"] == task and x["a"] == f"nf4_{k}") for k in keys]
    ps = holm([exact_p(int(r["only_a_correct"]), int(r["only_a_correct"]) + int(r["only_b_correct"])) for r in rs])
    for k, r, hp in zip(keys, rs, ps):
        abl.append((task, k, float(r["diff_b_minus_a_pp"]), float(r["g1_strat_low"]), float(r["g1_strat_high"]), hp))
assert [round(a[2], 2) for a in abl] == [6.67, 2.42, 2.73, -0.30, 7.58, 2.73, 1.82, 5.91, 0.00, 71.36]
assert all(abs(a[5] - b) < 6e-5 for a, b in zip(abl[:5], [0.0461, 0.1925, 0.1471, 1.0, 0.00235])) and abl[7][5] < 1e-3
latr = json.load(open("veri/per_request_latency.json", encoding="utf-8"))
assert all(len(latr[p]["latency_s"]) == 220 for p in PREC) and [sum(latr[p]["retry"]) for p in PREC] == [48, 44, 47]

for lang in ("TR", "EN"):
    t = lambda tr, en: tr if lang == "TR" else en
    num = lambda x, d=2: f"{x:.{d}f}".replace(".", t(",", "."))

    # G1 — architecture
    start(f"G1_mimari_{lang}", 560)
    title(t("Hibrit araç çağırma hattı", "Hybrid tool-calling pipeline"))
    steps = [(t("Aday getirme", "Retrieval"), t("ilk 3 + no_tool", "top 3 + no_tool"), PETROL_L, PETROL, "(1)"),
             (t("Seçim", "Selection"), t("logit + getirme", "logits + retrieval"), PETROL_L, PETROL, "(2)–(3)"),
             (t("Çağrı üretimi", "Generation"), t("3 örnek, açgözlü", "3 examples, greedy"), PEACH_L, PEACH_D, ""),
             (t("Doğrulama", "Validation"), "JSON Schema", LAV_L, LAV_D, ""),
             (t("Düzeltme", "Correction"), t("kaynak metin", "source span"), PEACH_L, PEACH_D, "")]
    bw, gap = 166, 20; x = 124; y0, bh = 170, 122; centers = []
    txt(52, y0 + bh / 2 + 10, t("İstek", "Request"), 24, "b", NEUT, "c")
    arrow(88, y0 + bh / 2, x - 4, y0 + bh / 2, INK, 2.2, head=6)
    for i, (h1, h2, fill, edge, eq) in enumerate(steps):
        rbox(x, y0, bw, bh, fill, edge)
        txt(x + bw / 2, y0 + 52, h1, 23, "b", edge, "c")
        txt(x + bw / 2, y0 + 90, h2, 20, "s", INK, "c")
        if eq: txt(x + bw / 2, y0 - 16, eq, 21, "m", MUTED, "c")
        centers.append(x + bw / 2)
        arrow(x + bw + 3, y0 + bh / 2, x + bw + gap - 3, y0 + bh / 2, INK, 2.2, head=6)
        x += bw + gap
    txt(x + 10, y0 + bh / 2 + 10, t("Çağrı", "Call"), 24, "b", NEUT, "l")
    txt(x + 10, y0 + bh / 2 + 40, t("yürütülmez", "not executed"), 18, "s", MUTED, "l")
    centers = [None] + centers   # keep old indexing: 1 retrieval, 2 selection, 3 generation, 4 validation, 5 correction
    # retry loop: validation -> generation
    xv, xg = centers[4], centers[3]; yb = y0 + bh
    c.setStrokeColor(HexColor(PEACH_D)); c.setLineWidth(2.4); c.setDash(7, 6)
    pth = c.beginPath(); pth.moveTo(xv, H - yb - 3); pth.curveTo(xv, H - yb - 60, xg, H - yb - 60, xg + 2, H - yb - 14)
    c.drawPath(pth, stroke=1, fill=0); c.setDash()
    arrow(xg + 2, yb + 24, xg + 1, yb + 4, PEACH_D, 2.4, head=6)
    txt((xv + xg) / 2, yb + 86, t("geçersizse: tek kısıtlı yeniden deneme", "if invalid: one constrained retry"), 22, "s", PEACH_D, "c")
    # frozen model strip
    sx0, sx1, sy = centers[1] - bw / 2, centers[4] + bw / 2, 440
    rbox(sx0, sy, sx1 - sx0, 58, "#F4F6F6", RULE, 12, 1.6)
    txt((sx0 + sx1) / 2, sy + 37, t("Dondurulmuş BİLGE-9B-Base", "Frozen BİLGE-9B-Base") + "  ·  BF16 / INT8 / NF4", 22, "b", INK, "c")
    for cx in (centers[2], centers[3]):
        line(cx, y0 + bh, cx, sy, RULE, 1.6) if cx != xg else line(cx, yb + 40, cx, sy, RULE, 1.6)
    # error attribution, eq. (4)
    txt(W / 2, 532, t("Hata ayrıştırması (4):  aday kapsamı H/N  ×  seçim S/H  ×  çağrı C/S", "Error attribution (4):  candidate recall H/N  ×  selection S/H  ×  call C/S"), 21, "s", MUTED, "c")
    end()

    # G2 — where the 220 calls are lost (NF4 flow + per-precision counts)
    start(f"G2_hata_akisi_{lang}", 590)
    title(t("Çağrıların kaybolduğu aşamalar", "Where calls are lost"))
    stages = [t("İstek", "Requests"), t("Aday listesinde", "In shortlist"), t("Doğru seçim", "Correct tool"), t("Doğru çağrı", "Correct call")]
    xs = [150, 450, 750, 1050]; top, k = 150, 1.25; bw2 = 34
    vals = flow["nf4"]
    for i, (xx, v) in enumerate(zip(xs, vals)):
        if i:
            ribbon(xs[i - 1] + bw2 / 2, top, top + vals[i - 1] * k, xx - bw2 / 2, top, top + v * k, PETROL_L)
            drop = vals[i - 1] - v
            ribbon(xs[i - 1] + bw2 / 2, top + v * k, top + vals[i - 1] * k, (xs[i - 1] + xx) / 2, top + vals[i - 1] * k + 34, top + vals[i - 1] * k + 34 + drop * k, "#F6D9C9")
            lab = [t("aday dışı", "not retrieved"), t("seçim hatası", "selection error"), t("doğru seçim sonrası", "after correct tool")][i - 1]
            txt((xs[i - 1] + xx) / 2 + 12, top + vals[i - 1] * k + 34 + drop * k / 2 + 8, f"{drop} {lab}", 20, "b", PEACH_D, "l")
        box(xx - bw2 / 2, top, bw2, v * k, PETROL, 6)
        txt(xx, top - 18, stages[i], 21, "b", INK, "c")
        txt(xx + bw2 / 2 + 10, top + 30, str(v), 26, "h", PETROL)
    # compact per-precision line
    yy = 565
    parts = []
    for p in PREC:
        a, b, cc, d = flow[p]; parts.append(f"{p.upper()}: {a} → {b} → {cc} → {d}")
    txt(W / 2, yy, "   ·   ".join(parts), 21, "s", MUTED, "c")
    txt(60, top + 20, "NF4", 26, "b", INK)
    end()

    # G3 — selection outcome × first-attempt schema validity (NF4)
    start(f"G3_secim_sema_{lang}", 420)
    title(t("Doğru araç ve ilk denemede şema uyumu", "Correct tool and first-attempt schema validity"))
    legend([(t("İlk denemede şemaya uygun", "Schema-valid on first attempt"), "square", PETROL), (t("Yeniden deneme gerekti", "Needed a retry"), "square", PEACH)], 132)
    sc = 3.6; x0 = 330
    for i, (key, lab, fin) in enumerate([("tool_correct", t("Doğru araç seçildi", "Correct tool selected"), 171), ("tool_wrong", t("Yanlış araç seçildi", "Wrong tool selected"), 0)]):
        n, v = cross[key]; y = 215 + i * 90
        txt(x0 - 22, y + 8, lab, 22, "b", INK, "r")
        box(x0, y - 22, v * sc, 44, PETROL, 6); box(x0 + v * sc + 4, y - 22, (n - v) * sc, 44, PEACH, 6)
        if v * sc > 60: txt(x0 + v * sc / 2, y + 8, str(v), 22, "b", "#FFFFFF", "c")
        else: txt(x0 + v * sc / 2, y - 32, str(v), 22, "b", PETROL, "c")
        txt(x0 + v * sc + 4 + (n - v) * sc / 2, y + 8, str(n - v), 22, "b", INK, "c")
        txt(1185, y + 8, f"{fin} " + t("doğru çağrı", "correct calls"), 21, "s", MUTED, "r")
    txt(W / 2, 395, t("İlk denemede şemaya uyan 173 yanıt = 160 doğru araç + 13 yanlış araç", "173 first-attempt schema-valid responses = 160 correct tool + 13 wrong tool"), 20, "s", MUTED, "c")
    end()

    # G4 — ablation effects with block-bootstrap intervals
    names4 = {"A1": t("Tüm etiketler", "All labels"), "A2": t("Etiket üretimi", "Generated label"), "A3": t("Yalnız model", "Model only"),
              "A4": t("Zorunlu ekleme yok", "No forced option"), "A9": t("Yalnız getirme", "Retrieval only"), "A5": t("Örnek yok", "No examples"),
              "A6": t("JSON durdurma yok", "No JSON stop"), "A7": t("İkinci deneme yok", "No retry"), "A8": t("Düzeltme yok", "No correction"), "A10": t("Ceza 1,1", "Penalty 1.1")}
    start(f"G4_bilesen_etkileri_{lang}", 660)
    title(t("Bileşen deneylerinin etkisi", "Effects of the ablations"))
    legend([(t("Holm p < 0,05", "Holm p < 0.05"), "dot", PETROL), (t("Anlamlı değil", "Not significant"), "ring", PETROL)], 132)
    X = lambda v: 520 + (v + 4) * 30           # -4 .. 16 pp
    for v in (-4, 0, 4, 8, 12, 16):
        line(X(v), 175, X(v), 600, INK if v == 0 else GRID, 1.6 if v == 0 else 1.5)
        txt(X(v), 625, str(v), 21, "s", MUTED, "c")
    txt(X(6), 655, t("A0 lehine fark (yüzde puan)", "Difference favouring A0 (pp)"), 21, "s", MUTED, "c")
    y = 200
    for gi, (task, glab) in enumerate((("selection", t("Seçim doğruluğu", "Selection accuracy")), ("end_to_end", t("Anlamsal çağrı doğruluğu", "Semantic call accuracy")))):
        txt(60, y, glab, 21, "b", MUTED); y += 36
        for (tk, k, d, lo, hi, hp) in [a for a in abl if a[0] == task]:
            txt(60, y + 8, k, 22, "b"); txt(140, y + 8, names4[k], 21, "s")
            if hi > 16:
                arrow(X(15.4), y, X(16.4), y, PETROL, 3, head=6)
                txt(X(15.2), y + 7, f"{num(d)} [{num(lo)}; {num(hi)}]" if lang == "TR" else f"{num(d)} [{num(lo)}, {num(hi)}]", 19, "b", PETROL, "r")
            else:
                line(X(lo), y, X(hi), y, PETROL, 3); dot(X(d), y, 9, PETROL, ring=hp >= 0.05)
            y += 34
        y += 14
    end()

    # G5 — per-request latency
    start(f"G5_gecikme_dagilimi_{lang}", 470)
    title(t("İstek başına uçtan uca gecikme", "End-to-end latency per request"))
    legend([(t("Tek deneme", "Single attempt"), "dot", PETROL), (t("Yeniden deneme", "With retry"), "dot", PEACH), (t("Medyan", "Median"), "tick", INK)], 132)
    lo_, hi_ = math.log10(0.5), math.log10(80)
    LX = lambda v: 200 + (math.log10(v) - lo_) / (hi_ - lo_) * 960
    for v in (0.5, 1, 2, 5, 10, 20, 50):
        line(LX(v), 170, LX(v), 410, GRID, 1.5); txt(LX(v), 440, num(v, 1) if v < 1 else str(v), 21, "s", MUTED, "c")
    rnd = random.Random(216)
    for i, p in enumerate(PREC):
        y = 215 + i * 75; txt(60, y + 9, p.upper(), 24, "b")
        L, Rt = latr[p]["latency_s"], latr[p]["retry"]
        for v, r_ in sorted(zip(L, Rt), key=lambda z: z[1]):
            dot(LX(max(v, 0.5)), y + rnd.uniform(-20, 20), 4.6, PEACH if r_ else PETROL)
        med = sorted(L)[109:111]; med = sum(med) / 2
        line(LX(med), y - 30, LX(med), y + 30, INK, 3.2)
    txt(W / 2 + 80, 466, t("Gecikme (sn, logaritmik)", "Latency (s, log scale)"), 21, "s", MUTED, "c")
    end()

    # G6 — graphical abstract
    start(f"G6_grafiksel_ozet_{lang}", 540)
    title(t("BİLGE-9B ile ek eğitim gerektirmeyen araç çağırma", "Training-free tool calling with BİLGE-9B"))
    chips = [(t("Aday getirme", "Retrieval"), PETROL_L, PETROL), (t("Logit ile seçim", "Logit selection"), PETROL_L, PETROL),
             (t("Çağrı üretimi", "Generation"), PEACH_L, PEACH_D), (t("Doğrulama", "Validation"), LAV_L, LAV_D)]
    cw, cg = 238, 40; x = (W - 4 * cw - 3 * cg) / 2
    for i, (lab, f_, e_) in enumerate(chips):
        rbox(x, 120, cw, 64, f_, None, 32); txt(x + cw / 2, 160, lab, 22, "b", e_, "c")
        if i < 3: arrow(x + cw + 6, 152, x + cw + cg - 6, 152, INK, 2, head=6)
        x += cw + cg
    cards = [("+54–56", t("doğru seçim", "correct selections"), t("330 istek, üç hassasiyet", "330 requests, three precisions"), PETROL),
             ("6,61 GiB" if lang == "TR" else "6.61 GiB", t("NF4 tepe bellek", "NF4 peak memory"), t("171 doğru çağrı (BF16: 17,00 GiB, 172)", "171 correct calls (BF16: 17.00 GiB, 172)"), LAV_D),
             ("214 / 14", t("geçerli / doğru", "valid / correct"), t("tekrar cezası 1,1 ile 220 çağrı", "220 calls with penalty 1.1"), PEACH_D)]
    cw, cg = 360, 30; x = (W - 3 * cw - 2 * cg) / 2
    for big, l1, l2, col in cards:
        rbox(x, 240, cw, 270, "#FFFFFF", GRID, 18, 2)
        txt(x + cw / 2, 345, big, 64, "h", col, "c")
        txt(x + cw / 2, 405, l1, 24, "b", INK, "c")
        txt(x + cw / 2, 455, l2, 19, "s", MUTED, "c")
        x += cw + cg
    end()
print("ok: G1–G6, TR and EN")
