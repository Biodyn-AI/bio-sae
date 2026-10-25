"""Check that headline numbers in the manuscript match the result files they come from.

Each entry names a claim, the value the manuscript states, and the path to read the true
value from. Anything that disagrees is printed and the script exits non-zero, so a number
cannot drift out of sync with its source between edits.
"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

RES = common.OUT_ROOT
TEX = common.PROJ / "paper/scientific_reports_revision/main.tex"
text = TEX.read_text(encoding="utf-8")

def jget(rel):
    return json.load(open(RES / rel))

checks, problems = [], []

def check(name, stated, actual, tol=0.0):
    ok = abs(stated - actual) <= tol if isinstance(actual, float) else stated == actual
    checks.append((name, stated, actual, ok))
    if not ok:
        problems.append(f"{name}: manuscript says {stated}, result file says {actual}")

def in_text(s):
    if s not in text:
        problems.append(f"string missing from manuscript: {s!r}")

flat = " ".join(text.split())          # whitespace-insensitive view for sentence-level checks

def in_flat(s):
    if " ".join(s.split()) not in flat:
        problems.append(f"string missing from manuscript: {s!r}")

# cohort composition
c = jget("E0_cohorts/composition.json")["atlas_extraction_cohort"]["by_cell_line"]
for line, n in (("Jurkat", 591), ("K562", 581), ("RPE1", 567), ("HepG2", 261)):
    check(f"cohort {line}", n, c[line.lower()])
in_text("591\nJurkat, 581 K562, 567 RPE1 and 261 HepG2")

# SVD capacity
L = jget("E6_svd_capacity/summary.json")["layers"]
check("svd rank L0", 403, L["0"]["svd_rank_matching_sae_varexpl"])
check("svd rank L17", 250, L["17"]["svd_rank_matching_sae_varexpl"])
check("k50 L11", 178, L["11"]["k_median_rho_50pct"])

# concepts
E7 = jget("E7_concepts/summary.json")
check("distinct programs", 18711, E7["resolutions"]["1.0"]["n_programs"])
check("total atoms", 82525, E7["n_features_total"])

# seed stability
E8 = jget("E8_seed_stability/summary.json")
check("L0 mean best cosine", 0.282, round(E8["0"]["init_pairs_mean_best_cosine"], 3), 0.001)
check("L11 mean best cosine", 0.294, round(E8["11"]["init_pairs_mean_best_cosine"], 3), 0.001)

# causal arms
E5 = jget("E5_causal_v2/results.json")["aggregates"]
for arm, stated in (("top_annotated", 1.04), ("random_annotated", 0.94), ("random_any", 0.97)):
    actual = E5[arm]["all_positions"]["ratios_abs"]["heldout_term"]["median"]
    check(f"heldout median {arm}", stated, round(actual, 2), 0.005)

# cross-line total
import numpy as np
tot_tf = tot_sig = 0
for line in ("k562", "rpe1", "jurkat", "hepg2"):
    p = RES / f"E3_cell_level/{line}_main/k562sae/per_target.json"
    if not p.exists():
        continue
    tf = [r for r in json.load(open(p))["per_target"] if r["role"] == "tf"]
    ps = [r["DoRothEA_all_cell_p"] for r in tf if "DoRothEA_all_cell_p" in r]
    q = common.bh_fdr(ps)
    tot_tf += len(ps); tot_sig += int((q < 0.05).sum())
check("cross-line significant", 1, tot_sig)
check("cross-line panel", 66, tot_tf)

# external datasets: the control comparison the paper's positive claim rests on
from scipy.stats import fisher_exact
norman = jget("E10_external/norman/results.json")["per_target"]
tf = [r for r in norman if r.get("role", "tf") == "tf"]
nt = [r for r in norman if r.get("role") == "non_tf_control"]
check("norman TF panel", 16, len(tf))
check("norman control panel", 10, len(nt))
in_text("3 of 13 cases (23\\%)")
# external specificity control: every control perturbation in the denominator
ec = jget("E12_external_control/norman.json")["comparisons"]
abc, alls = ec["DoRothEA_ABC"], ec["DoRothEA_all"]
check("external ABC factors enriched", 3, abc["n_factors_enriched"])
check("external ABC factors", 13, abc["n_factors"])
check("external ABC controls enriched", 1, abc["n_controls_enriched"])
check("external controls", 10, abc["n_controls"])
check("external ABC control tests", 130, abc["n_control_tests"])
check("external ABC significant control tests", 1, abc["n_control_tests_significant"])
check("external ABC Fisher p", 0.60, round(abc["fisher_p_two_sided"], 2))
check("external all-tier factors enriched", 4, alls["n_factors_enriched"])
check("external all-tier factors", 16, alls["n_factors"])
check("external all-tier controls enriched", 8, alls["n_controls_enriched"])
check("external all-tier Fisher p", 0.014, round(alls["fisher_p_two_sided"], 3))
in_text("$p = 0.60$")
in_text("8 of the 10 control perturbations")
in_flat("Fisher's exact test on 3 of 13 against 1 of 10 gives $p = 0.60$")
# the paper must not still claim the superseded separation
for banned in ("15\\% of factors against 1\\%", "fifteenfold separation",
               "genuinely factor-specific target signal"):
    if banned in text:
        problems.append(f"superseded claim still present: {banned!r}")

# self-detection of the perturbed gene: one scorable set, one rule per readout
sd = jget("E11_self_detection/summary.json")
k562, pooled = sd["per_line"]["k562"], sd["pooled"]
check("k562 scorable", 16, k562["n_scorable"])
check("k562 DE detects", 15, k562["de_detected"])
check("k562 SAE detects", 1, k562["sae_detected"])
check("pooled scorable", 61, pooled["n_scorable"])
check("pooled DE detects", 55, pooled["de_detected"])
check("pooled SAE detects", 2, pooled["sae_detected"])
in_text("\\textbf{15 of 16}")
in_text("\\textbf{1 of 16}")
in_flat("recovered by differential expression in 55 of the 61 and by the feature responses in 2")
in_flat("Of the 68 perturbed factors across the four lines (20, 16, 16 and 16), 61 are scorable")
in_flat("56 against 2 under the matched top-100 rule")
check("k562 matched DE", 16, k562["matched_de"])
check("k562 matched SAE", 1, k562["matched_sae"])
check("pooled matched DE", 56, pooled["matched_de"])
check("pooled matched SAE", 2, pooled["matched_sae"])
check("k562 targets with no responding feature", 14,
      k562["n_scorable"] - k562["n_with_responding_feature"])
check("pooled targets with no responding feature", 51,
      pooled["n_scorable"] - pooled["n_with_responding_feature"])
check("pooled exclusions", 7, pooled["n_targets"] - pooled["n_scorable"])
check("k562 median DE rank", 1.0, k562["median_de_rank"], tol=1e-9)
in_flat("14 of the 16 targets elicit no responding feature")
in_flat("in 51 of the 61 scorable factors no feature responds at all")

# sample-size sweep: recovery scored over the scorable factors only
sweep = [r for r in jget("E3_cell_level/k562_main/k562sae/sweep.json")["rows"] if r["role"] == "tf"]
ns = sorted({r["n"] for r in sweep})
have = {}
for r in sweep:
    have.setdefault(r["gene"], set()).add(r["n"])
balanced = {g for g, v in have.items() if set(ns) <= v}
ev_k562 = {r["gene"] for r in sd["per_target"] if r["line"] == "k562" and r["scorable"]}
ev_sweep = balanced & ev_k562
check("sweep factors", 14, len(balanced))
check("sweep scorable factors", 11, len(ev_sweep))
rec = {n: 100 * sum(r["self_detected"] for r in sweep if r["n"] == n and r["gene"] in ev_sweep)
       / sum(1 for r in sweep if r["n"] == n and r["gene"] in ev_sweep) for n in ns}
check("sweep recovery n=10 (%)", 6.4, round(rec[min(ns)], 1))
check("sweep recovery n=50 (%)", 9.1, round(rec[50], 1))
in_flat("rises from 6.4\\% at $n{=}10$ to 9.1\\% at $n{=}50$")

# sweep enrichment: over all draws of the factors testable against DoRothEA, no prediction = failure
pt = {r["gene"]: r for r in
      jget("E3_cell_level/k562_main/k562sae/per_target.json")["per_target"]}
testable = {g for g in balanced if pt[g].get("n_known_DoRothEA_all", 0) >= 5}
check("sweep testable factors", 13, len(testable))
enr = {}
for n in ns:
    sub = [r for r in sweep if r["n"] == n and r["gene"] in testable]
    hits = [r for r in sub if r.get("DoRothEA_all_p", 1.0) < 0.05]
    enr[n] = round(100 * len(hits) / len(sub), 1)
    if {r["gene"] for r in hits} - {"MAX"}:
        problems.append(f"sweep: enriched draws at n={n} are not all MAX")
check("sweep enrichment n=10 (%)", 1.2, enr[10])
check("sweep enrichment n=50 (%)", 4.2, enr[50])
check("sweep enrichment n=100 (%)", 2.7, enr[100])
in_flat("rises from 1.2\\% at $n{=}10$ to 4.2\\% at $n{=}50$ and falls back to 2.7\\% at $n{=}100$")

# wider-distribution dictionary, same scorable set
mt = json.load(open(RES / "E3_cell_level/k562_main/multitissue/per_target.json"))["per_target"]
mt_ev = [r for r in mt if r["role"] == "tf" and r["gene"] in ev_k562]
check("multitissue scorable", 16, len(mt_ev))
check("multitissue recovered", 0, sum(r["self_gene_in_prediction"] for r in mt_ev))
in_flat("recovery of the perturbed gene in none of the 16 scorable targets")

# causal ablation: medians as stored, and the null as implemented
agg = jget("E5_causal_v2/results.json")["aggregates"]
med = {a: agg[a]["all_positions"]["ratios_abs"]["topk_vs_all_other"]["median"] for a in agg}
check("causal top-20 specificity, richly annotated", 35.5, round(med["top_annotated"], 1))
check("causal top-20 specificity, random annotated", 64.2, round(med["random_annotated"], 1))
check("causal top-20 specificity, random feature", 62.1, round(med["random_any"], 1))
in_flat("arm, 64.2$\\times$ and 62.1$\\times$ in the two random arms")
feats = jget("E5_causal_v2/results.json")["features"]
no_heldout = [f for f in feats if not f.get("heldout_available", True)]
check("causal features without held-out set", 14, len(no_heldout))
if any(f.get("n_annotations", 0) for f in no_heldout) or \
        any(f.get("arms") != ["random_any"] for f in no_heldout):
    problems.append("causal: features without a held-out set are not all unannotated random-arm features")

# unit of replication: median per-factor design effect over the K562 factors
k562_tf = [r for r in jget("E3_cell_level/k562_main/k562sae/per_target.json")["per_target"]
           if r["role"] == "tf"]
import numpy as _np
check("median design effect", 1.61, round(float(_np.median([r["design_effect"] for r in k562_tf])), 2))
check("median ICC x 1e6", 298, round(1e6 * float(_np.median([r["median_icc_active_features"] for r in k562_tf]))))
in_flat("the per-factor design effect has a median of 1.61")

# external Perturb-seq: median, not mean, number of DE genes per factor
ext = [r for r in jget("E10_external/norman/results.json")["per_target"] if r["role"] == "tf"]
check("norman median DE genes", 128, int(_np.median([r["n_de_genes"] for r in ext])))
in_flat("yields a median of 128 differentially expressed genes")

# the earlier mismatched denominators must not reappear
for banned in ("in 15 of\n16 targets", "detects it in 1 of 20",
               "detected in 2 of 68 factors", "Detection of the knockdown rises",
               "detection of the knockdown at 0 of 20", "from 5.0\\% to 7.1\\%",
               "(7.7\\% to 27.5\\%)", "bootstrap draws", "model's gene vocabulary",
               "same test, on the same cells", "64.3$\\times$", "yields 405 differentially",
               "2.46 or below for every pair", "mean-activation decile",
               "same size and activation level", "decoded and substituted",
               "$p = 0.62$", "8 of the 9 control", "1 of 9 perturbations"):
    if banned in text or " ".join(banned.split()) in flat:
        problems.append(f"mismatched-denominator phrasing still present: {banned!r}")

print(f"{sum(1 for c in checks if c[3])}/{len(checks)} numeric checks passed")
for n, s, a, ok in checks:
    if not ok:
        print(f"  MISMATCH {n}: text {s} vs data {a}")
if problems:
    print("\nproblems:")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("all manuscript numbers match their result files")
