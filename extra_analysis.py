"""Additional NF4 experiments (release v1.1): penalty-matched baseline, repetition-penalty sweep and logit measurement.
Reads the recorded results (no experiment is run), checks every value reported in the manuscript and writes the
figure/table inputs veri/s6_penalty_sweep.csv, veri/s7_penalty_matched_baseline.csv and veri/s8_penalty_logit_summary.json.
Standard library only. Run from the repository root:  python3 extra_analysis.py"""
import csv, json, math, os, statistics
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
R, X = Path("results"), Path("results/extra")
load = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))

def mcnemar(a, b):
    """a, b: paired lists of booleans -> (only a, only b, exact two-sided conditional p)"""
    oa = sum(x and not y for x, y in zip(a, b)); ob = sum(y and not x for x, y in zip(a, b)); n = oa + ob
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(oa, ob) + 1)) / 2 ** n) if n else 1.0
    return oa, ob, p

def wilson(k, n, z=1.959963984540054):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - h), 2), round(100 * (c + h), 2)

def pct(xs, q):
    """linear-interpolation percentile (same definition as numpy's default)"""
    xs = sorted(xs); i = (len(xs) - 1) * q / 100; lo = math.floor(i); hi = math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)

# ---------------------------------------------------------------- tool selection, 330 requests (NF4)
b11 = {r["id"]: r for r in load(R / "nf4_baseline_tool_selection_test.json")["results"]}
b10 = {r["id"]: r for r in load(X / "nf4_baseline_rp100_tool_selection_test.json")["results"]}
hy = {r["request_id"]: r for r in load(R / "nf4_hybrid_tool_selection_test.json")["results"]}
ids = sorted(b11); assert ids == sorted(b10) == sorted(hy) and len(ids) == 330
selection = {"baseline_penalty_1.1": sum(b11[i]["correct"] for i in ids), "baseline_penalty_1.0": sum(b10[i]["correct"] for i in ids),
             "hybrid": sum(hy[i]["correct"] for i in ids),
             "same_tool_at_both_penalties": sum(b11[i]["predicted_tool"] == b10[i]["predicted_tool"] for i in ids)}
sel_test = mcnemar([b10[i]["correct"] for i in ids], [hy[i]["correct"] for i in ids])
assert selection == {"baseline_penalty_1.1": 234, "baseline_penalty_1.0": 234, "hybrid": 290, "same_tool_at_both_penalties": 330}, selection
assert sel_test[:2] == (15, 71) and f"{sel_test[2]:.1e}" == "7.1e-10", sel_test

# ---------------------------------------------------------------- tool calling, 220 requests (NF4)
E = {k: {r["id"]: r for r in load(p)["results"]} for k, p in {
    "baseline_1.1": R / "nf4_baseline_agent_end_to_end_test.json", "baseline_1.0": X / "nf4_baseline_rp100_agent_end_to_end_test.json",
    "1.0": R / "ablation/nf4_a0_end_to_end.json", "1.01": X / "nf4_hybrid_rp101_end_to_end.json", "1.02": X / "nf4_hybrid_rp102_end_to_end.json",
    "1.05": X / "nf4_hybrid_rp105_end_to_end.json", "1.1": R / "ablation/nf4_a10_end_to_end.json", "1.2": X / "nf4_hybrid_rp120_end_to_end.json"}.items()}
tid = sorted(E["1.0"]); assert all(sorted(v) == tid for v in E.values()) and len(tid) == 220
SWEEP = ["1.0", "1.01", "1.02", "1.05", "1.1", "1.2"]
first = lambda k, i: bool(E[k][i]["argument_details"]["attempts"][0]["schema_valid"]) if "argument_details" in E[k][i] else bool(E[k][i]["schema_valid"])
count = lambda k, f: sum(bool(E[k][i][f]) for i in tid)
sem = lambda k: [bool(E[k][i]["semantic_call_correct"]) for i in tid]

rep = load(X / "summary_penalty_diagnostic.json")["token_repetition_first_attempt"]     # counted in Colab with the model tokenizer
sweep = []
for k in SWEEP:
    n_ok = count(k, "semantic_call_correct"); lo, hi = wilson(n_ok, 220); oa, ob, p = mcnemar(sem("1.0"), sem(k))
    sweep.append({"penalty": k, "tool_correct": count(k, "tool_correct"), "first_schema_valid": sum(first(k, i) for i in tid),
                  "final_schema_valid": count(k, "schema_valid"), "strict_correct": count(k, "strict_call_correct"), "semantic_correct": n_ok,
                  "semantic_correct_pct": round(100 * n_ok / 220, 2), "wilson95_low": lo, "wilson95_high": hi,
                  "lost_vs_penalty_1.0": oa, "gained_vs_penalty_1.0": ob, "mcnemar_exact_p_unadjusted": p,
                  "mean_latency_s": round(statistics.mean(E[k][i]["total_latency_seconds"] for i in tid), 2),
                  "repeated_token_share_pct": round(100 * rep[k]["share_already_in_context"], 1)})
assert [(s["first_schema_valid"], s["final_schema_valid"], s["semantic_correct"]) for s in sweep] == \
       [(173, 220, 171), (122, 220, 162), (65, 219, 112), (0, 211, 14), (0, 214, 14), (0, 214, 14)], sweep
assert [s["tool_correct"] for s in sweep] == [173] * 6
assert [(s["lost_vs_penalty_1.0"], s["gained_vs_penalty_1.0"]) for s in sweep] == [(0, 0), (9, 0), (59, 0), (157, 0), (157, 0), (157, 0)]
assert [f"{s['mcnemar_exact_p_unadjusted']:.2g}" for s in sweep[1:]] == ["0.0039", "3.5e-18", "1.1e-47", "1.1e-47", "1.1e-47"]
assert [s["mean_latency_s"] for s in sweep] == [4.21, 5.42, 4.79, 10.73, 10.73, 10.76]
assert [s["repeated_token_share_pct"] for s in sweep] == [90.7, 81.2, 72.5, 1.0, 0.9, 0.9]
ok = {k: {i for i in tid if E[k][i]["semantic_call_correct"]} for k in SWEEP}
assert all(ok[b] <= ok[a] for a, b in zip(SWEEP, SWEEP[1:]))                      # losses are nested
att = lambda k, i, j: E[k][i]["argument_details"]["attempts"][j]["response"]
identical_11_12 = sum(att("1.1", i, 0) == att("1.2", i, 0) and att("1.1", i, 1) == att("1.2", i, 1) for i in tid)
identical_105_11_first = sum(att("1.05", i, 0) == att("1.1", i, 0) for i in tid)
assert (identical_11_12, identical_105_11_first) == (220, 206)
assert all(E[k][i]["selected_tool"] == E["1.0"][i]["selected_tool"] for k in SWEEP for i in tid)

baseline = []
for name, k in (("baseline, penalty 1.1 (model default)", "baseline_1.1"), ("baseline, penalty 1.0", "baseline_1.0"), ("hybrid, penalty 1.0", "1.0")):
    n_ok = count(k, "semantic_call_correct"); lo, hi = wilson(n_ok, 220)
    baseline.append({"system": name, "tool_correct": count(k, "tool_correct"), "json_valid": count(k, "json_valid"),
                     "first_schema_valid": sum(first(k, i) for i in tid), "final_schema_valid": count(k, "schema_valid"),
                     "strict_correct": count(k, "strict_call_correct"), "semantic_correct": n_ok,
                     "semantic_correct_pct": round(100 * n_ok / 220, 2), "wilson95_low": lo, "wilson95_high": hi,
                     "mean_latency_s": round(statistics.mean(E[k][i]["total_latency_seconds"] for i in tid), 2)})
assert [(b["tool_correct"], b["json_valid"], b["final_schema_valid"], b["strict_correct"], b["semantic_correct"]) for b in baseline] == \
       [(158, 0, 0, 0, 0), (162, 123, 88, 78, 80), (173, 220, 220, 170, 171)], baseline
assert (baseline[1]["wilson95_low"], baseline[1]["wilson95_high"]) == (30.29, 42.90)
call_test = mcnemar(sem("baseline_1.0"), sem("1.0"))
tool_test = mcnemar([bool(E["baseline_1.0"][i]["tool_correct"]) for i in tid], [bool(E["1.0"][i]["tool_correct"]) for i in tid])
assert call_test[:2] == (13, 104) and f"{call_test[2]:.1e}" == "8.5e-19" and tool_test[:2] == (20, 31) and round(tool_test[2], 2) == 0.16
_dec = json.JSONDecoder()
def starts_with_object(s):
    try: return isinstance(_dec.raw_decode(s.lstrip())[0], dict)
    except ValueError: return False
begins_with_json = sum(starts_with_object(E["baseline_1.0"][i]["argument_response"]) for i in tid); assert begins_with_json == 176

# ---------------------------------------------------------------- logit measurement along the penalty-free path
diag = load(X / "nf4_penalty_logit_diagnostic.json"); D = diag["results"]; S = [s for r in D for s in r["steps"]]
assert diag["library_formula_matches_manual"] is True and diag["logit_source"].startswith("logits") and len(D) == 220 and len(S) == 10275
seen = [s for s in S if s["token_seen"]]; top = [s["top_logit"] for s in S]; gap = [s["top_logit"] - s["best_unseen_logit"] for s in seen]
logit = {"requests": len(D), "steps": len(S), "vocabulary_size": D[0]["vocab_size"],
         "texts_equal_to_recorded_first_attempts": sum(r["matches_recorded_first_attempt"] for r in D),
         "share_of_chosen_tokens_already_in_context_pct": round(100 * len(seen) / len(S), 1),
         "chosen_logit_p5_median_p95": [pct(top, 5), pct(top, 50), pct(top, 95)],
         "vocabulary_mean_logit_median": round(pct([s["vocab_mean"] for s in S], 50), 2),
         "vocabulary_std_logit_median": round(pct([s["vocab_std"] for s in S], 50), 2),
         "lead_over_best_unseen_token_p5_median_p95": [pct(gap, 5), pct(gap, 50), pct(gap, 95)],
         "share_of_integer_chosen_logits_pct": round(100 * sum(t == round(t) for t in top) / len(top), 2), "per_penalty": {}}
for p in diag["penalties"]:
    k = str(p); f0 = [r["first_changed_step"][k] for r in D]; ch = [s for s in S if s["penalized"][k]["changed"]]
    logit["per_penalty"][k] = {"requests_changed_at_first_token": sum(x == 0 for x in f0),
                               "requests_changed_at_any_step": sum(x is not None for x in f0),
                               "median_logit_reduction_of_chosen_token": round(pct([s["top_logit"] * (1 - 1 / p) for s in seen], 50), 2),
                               "changed_steps_choosing_unseen_token_pct": round(100 * sum(not s["penalized"][k]["seen"] for s in ch) / len(ch), 1)}
assert logit["vocabulary_size"] == 144000 and logit["texts_equal_to_recorded_first_attempts"] == 220
assert logit["share_of_chosen_tokens_already_in_context_pct"] == 90.7 and logit["chosen_logit_p5_median_p95"] == [209.0, 228.0, 239.0]
assert (logit["vocabulary_mean_logit_median"], logit["vocabulary_std_logit_median"]) == (200.5, 3.0)
assert logit["lead_over_best_unseen_token_p5_median_p95"] == [2.0, 8.0, 12.0] and logit["share_of_integer_chosen_logits_pct"] == 99.96
assert [logit["per_penalty"][k]["requests_changed_at_first_token"] for k in ("1.01", "1.02", "1.05", "1.1", "1.2")] == [0, 109, 220, 220, 220]
assert [logit["per_penalty"][k]["median_logit_reduction_of_chosen_token"] for k in ("1.01", "1.02", "1.05", "1.1", "1.2")] == [2.26, 4.47, 10.86, 20.73, 38.0]
assert all(v["changed_steps_choosing_unseen_token_pct"] == 100.0 for v in logit["per_penalty"].values())

# ---------------------------------------------------------------- write the inputs of Table 4 (row), Table 7 and Figure 7
def write_csv(path, rows_):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_[0])); w.writeheader(); w.writerows(rows_)
write_csv("veri/s6_penalty_sweep.csv", sweep)
write_csv("veri/s7_penalty_matched_baseline.csv", baseline)
Path("veri/s8_penalty_logit_summary.json").write_text(json.dumps({
    "selection_330": selection, "selection_baseline_1.0_vs_hybrid": dict(zip(("only_baseline", "only_hybrid", "p_unadjusted"), sel_test)),
    "calls_baseline_1.0_vs_hybrid": dict(zip(("only_baseline", "only_hybrid", "p_unadjusted"), call_test)),
    "correct_tool_baseline_1.0_vs_hybrid": dict(zip(("only_baseline", "only_hybrid", "p_unadjusted"), tool_test)),
    "baseline_1.0_responses_beginning_with_json_object": begins_with_json,
    "identical_outputs": {"penalty_1.1_vs_1.2_both_attempts": identical_11_12, "penalty_1.05_vs_1.1_first_attempt": identical_105_11_first},
    "logit_measurement": logit}, indent=2) + "\n", encoding="utf-8")
if __name__ == "__main__":
    print("ok: all reported values of the additional experiments agree with the records; veri/s6, s7 and s8 written")
