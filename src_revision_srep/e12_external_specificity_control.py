"""E12 — is target recovery on the external Perturb-seq data specific to transcription factors?

E10 runs ten perturbations of genes absent from every reference network through the same
pipeline as the transcription factors. Here each control's predicted target set is tested
against the *same* regulons as the factors, and the two arms are compared at the level of
independent perturbations: how many factors enrich for their own regulon, against how many
control perturbations enrich for at least one factor's regulon.

A perturbation that produces no predicted set cannot enrich for anything, so it stays in the
denominator as a failure, as everywhere else in this work. The count that leaves such
perturbations out is reported alongside, labelled as such.

Outputs: experiments/revision_srep/E12_external_control/<run>.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
from e10_external_datasets import DATASETS, TOP_N  # noqa: E402

OUT = common.OUT_ROOT / "E12_external_control"
FDR = 0.05
MIN_TARGETS = 5


def measured_symbols(dataset):
    import anndata as ad
    cfg = DATASETS[dataset]
    a = ad.read_h5ad(cfg["path"], backed="r")
    sym = a.var[cfg["var_symbol"]] if cfg["var_symbol"] else a.var_names
    return {str(s) for s in sym}


def arm_tests(rows, regulons, universe, alt=False):
    """Per perturbation: list of (regulon, p) for a non-empty predicted set, else None."""
    out = {}
    for r in rows:
        pred = (r["alt"] if alt else r)["predicted_genes_cell_level"][:TOP_N]
        if not pred:
            out[r["gene"]] = None
            continue
        out[r["gene"]] = [(tf, common.hypergeom_enrichment(set(pred) - {r["gene"]}, known,
                                                           universe)[0])
                          for tf, known in regulons.items()]
    return out


def compare(res, reference, measured, alt=False):
    universe = len(measured)
    tfs = [r for r in res["per_target"] if r.get("role", "tf") == "tf"]
    ctrls = [r for r in res["per_target"] if r.get("role") == "non_tf_control"]
    regulons = {}
    for r in tfs:
        known = {g for g in reference.get(r["gene"], set()) if g in measured} - {r["gene"]}
        if len(known) >= MIN_TARGETS:
            regulons[r["gene"]] = known

    # factor arm: own predicted set against own regulon, BH across the panel;
    # a factor with no predicted set scores p = 1
    tf_p, n_tf_pred = [], 0
    for tf, known in regulons.items():
        row = next(r for r in tfs if r["gene"] == tf)
        pred = (row["alt"] if alt else row)["predicted_genes_cell_level"][:TOP_N]
        n_tf_pred += bool(pred)
        tf_p.append(common.hypergeom_enrichment(set(pred) - {tf}, known, universe)[0]
                    if pred else 1.0)
    tf_q = common.bh_fdr(tf_p)
    n_tf_sig = int((tf_q < FDR).sum())

    # control arm: every control's predicted set against every factor's regulon,
    # BH across all tests within the arm
    tests = arm_tests(ctrls, regulons, universe, alt=alt)
    with_pred = [g for g, t in tests.items() if t is not None]

    def control_hits(include_empty):
        keys, ps = [], []
        for g, t in tests.items():
            if t is None:
                if include_empty:
                    keys += [(g, tf) for tf in regulons]
                    ps += [1.0] * len(regulons)
                continue
            keys += [(g, tf) for tf, _ in t]
            ps += [p for _, p in t]
        q = common.bh_fdr(ps)
        sig = {k for k, qq in zip(keys, q) if qq < FDR}
        return len(ps), len(sig), len({g for g, _ in sig})

    from scipy.stats import fisher_exact
    n_tests_all, n_sig_all, n_ctrl_hit_all = control_hits(True)
    n_tests_pred, n_sig_pred, n_ctrl_hit_pred = control_hits(False)
    n_ctrl = len(ctrls)
    fisher_all = fisher_exact([[n_tf_sig, len(regulons) - n_tf_sig],
                               [n_ctrl_hit_all, n_ctrl - n_ctrl_hit_all]])[1]
    fisher_pred = fisher_exact([[n_tf_sig, len(regulons) - n_tf_sig],
                                [n_ctrl_hit_pred, len(with_pred) - n_ctrl_hit_pred]])[1]
    return {
        "n_factors": len(regulons),
        "n_factors_with_prediction": n_tf_pred,
        "n_factors_enriched": n_tf_sig,
        "n_controls": n_ctrl,
        "controls_without_prediction": sorted(g for g, t in tests.items() if t is None),
        # primary: every control perturbation in the denominator
        "n_controls_enriched": n_ctrl_hit_all,
        "n_control_tests": n_tests_all,
        "n_control_tests_significant": n_sig_all,
        "fisher_p_two_sided": float(fisher_all),
        # alternative: controls without a predicted set left out
        "excluding_empty": {"n_controls": len(with_pred),
                            "n_controls_enriched": n_ctrl_hit_pred,
                            "n_control_tests": n_tests_pred,
                            "n_control_tests_significant": n_sig_pred,
                            "fisher_p_two_sided": float(fisher_pred)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="norman")
    ap.add_argument("--run", default=None, help="E10 output folder (default: the dataset)")
    ap.add_argument("--alt", action="store_true",
                    help="use the alternative effect scale stored in the same E10 run")
    args = ap.parse_args()
    run = args.run or args.dataset
    res = json.load(open(common.OUT_ROOT / "E10_external" / run / "results.json"))
    measured = measured_symbols(args.dataset)
    refs = {"DoRothEA_ABC": common.load_dorothea(("A", "B", "C")),
            "DoRothEA_all": common.load_dorothea(None)}
    out = {name: compare(res, ref, measured, alt=args.alt) for name, ref in refs.items()}
    for name, r in out.items():
        e = r["excluding_empty"]
        print(f"{name:13s} factors {r['n_factors_enriched']}/{r['n_factors']} | controls "
              f"{r['n_controls_enriched']}/{r['n_controls']} (tests {r['n_control_tests_significant']}"
              f"/{r['n_control_tests']}), p={r['fisher_p_two_sided']:.3f} | excluding empty: "
              f"{e['n_controls_enriched']}/{e['n_controls']} (tests "
              f"{e['n_control_tests_significant']}/{e['n_control_tests']}), "
              f"p={e['fisher_p_two_sided']:.3f}")
    OUT.mkdir(parents=True, exist_ok=True)
    tag = run + ("_alt" if args.alt else "")
    common.write_json(OUT / f"{tag}.json", {"run": run, "alt_effect_scale": args.alt,
                                            "comparisons": out}, seed=42)


if __name__ == "__main__":
    main()
