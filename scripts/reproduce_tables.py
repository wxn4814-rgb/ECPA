"""Recompute the paper's main tables, ablation, and paired bootstrap from frozen edges.

This is prediction rescoring, not a rerun of baseline inference. No paper text is needed.
"""
from pathlib import Path
import argparse
import json
import math
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "scripts"))
from score_alignment import evaluate, read

KINDS = ["one_to_one_including_unchanged", "split", "merge", "regroup", "complex"]


def close(actual, expected, label):
    if actual is None or expected is None:
        if actual != expected:
            raise AssertionError(label)
    elif not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
        raise AssertionError(f"{label}: computed {actual}; archived {expected}")


def compact(score):
    edge = score["edge_metrics"]
    return {"tp":edge["tp"], "fp":edge["fp_vs_reference"], "fn":edge["fn"],
            **{k:edge[k] for k in ("precision", "recall", "f1")},
            "groups":{kind:{"correct":score["groups"][kind]["correct"],
                            "total":score["groups"][kind]["total"],
                            "rate":score["groups"][kind]["complete_rate"]} for kind in KINDS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new file.")
    evaluation = ROOT / "results/evaluation"
    manifest = read(evaluation / "manifest.json")
    expected = read(ROOT / "results/main_results.json")
    expected_per_document = read(ROOT / "results/per_document_counts.json")
    bootstrap = read(ROOT / "results/bootstrap.json")
    main_ids = [m["id"] for m in manifest["methods"] if m["role"] == "main"]
    comparison_ids = bootstrap["comparison_order"]
    labels = {m["id"]:m["label"] for m in manifest["methods"]}
    results, per_doc, masks = {}, {}, {}
    checks = 0
    for dataset in manifest["datasets"]:
        ds = dataset["id"]
        reference = read(evaluation / dataset["reference"])
        assert len(reference["case_ids"]) == dataset["documents"]
        results[ds], per_doc[ds], masks[ds] = {}, {}, {}
        for method in manifest["methods"]:
            mid = method["id"]
            predictions = read(evaluation / dataset["predictions"][mid])
            score = evaluate(predictions, reference)
            actual = compact(score)
            archived = expected["datasets"][ds][mid]
            for key in ["tp", "fp", "fn", "precision", "recall", "f1"]:
                close(actual[key], archived[key], ds+"/"+mid+"/"+key)
                checks += 1
            for kind in KINDS:
                for key in ["correct", "total", "rate"]:
                    close(actual["groups"][kind][key], archived["groups"][kind][key],
                          ds+"/"+mid+"/"+kind+"/"+key)
                    checks += 1
            results[ds][mid] = actual
            per_doc[ds][mid] = score["per_document_counts"]
            archived_counts = expected_per_document["datasets"][ds][mid]
            assert set(archived_counts) == set(per_doc[ds][mid])
            for cid, row in per_doc[ds][mid].items():
                for key in ("tp", "fp", "fn"):
                    close(row[key], archived_counts[cid][key], ds+"/"+mid+"/"+cid+"/"+key)
                    checks += 1
            masks[ds][mid] = score["mask"]
        print(f"{dataset['label']}: rescored {len(manifest['methods'])} frozen prediction sets",
              flush=True)
    intervals = {}
    for dataset in manifest["datasets"]:
        ds = dataset["id"]
        order = bootstrap["datasets"][ds]["resampling_case_ids"]
        assert len(order) == dataset["documents"] and len(order) == len(set(order))
        assert set(order) == set(per_doc[ds]["ECPA"])
        methods = ["ECPA", *comparison_ids]
        counts = np.array([[[per_doc[ds][m][cid][k] for k in ("tp", "fp", "fn")]
                            for m in methods] for cid in order], dtype=np.int64)
        n, samples = len(order), bootstrap["resamples"]
        draw = np.random.default_rng(bootstrap["seed"]).multinomial(
            n, np.ones(n)/n, size=samples)
        sums = (draw @ counts.reshape(n, -1)).reshape(samples, len(methods), 3)
        f1 = 2*sums[:,:,0] / (2*sums[:,:,0] + sums[:,:,1] + sums[:,:,2])
        intervals[ds] = {}
        for i, mid in enumerate(comparison_ids, 1):
            interval = np.quantile(100*(f1[:,0]-f1[:,i]), [0.025, 0.975]).tolist()
            archived = bootstrap["datasets"][ds]["comparisons"][mid]["ci95_percentage_points"]
            for j in range(2):
                close(interval[j], archived[j], ds+"/"+mid+"/CI")
                checks += 1
            intervals[ds][mid] = interval
    table_i = {ds:[{"method":labels[mid], **{kind:100*results[ds][mid]["groups"][kind]["rate"]
                                            for kind in KINDS}} for mid in main_ids]
               for ds in results}
    table_ii = {ds:[{"method":labels[mid], **{k:100*results[ds][mid][k]
                                            for k in ("precision", "recall", "f1")}}
                    for mid in main_ids] for ds in results}
    table_iii = {ds:[{"method":labels[mid], "FP":results[ds][mid]["fp"], "FN":results[ds][mid]["fn"],
                      "F1":100*results[ds][mid]["f1"],
                      "CGR":100*results[ds][mid]["groups"]["complex"]["rate"]}
                     for mid in ["ECPA", *comparison_ids]] for ds in results}
    output = {"status":"passed", "scope":"Frozen prediction rescoring; inference not rerun.",
              "numerical_checks":checks, "metric_units":"percentages in tables; fractions in counts_and_rates",
              "table_I_complete_edit_recovery":table_i, "table_II_link_level":table_ii,
              "table_III_ablation":table_iii, "bootstrap_CI_percentage_points":intervals,
              "bootstrap_seed":bootstrap["seed"], "bootstrap_resamples":bootstrap["resamples"],
              "counts_and_rates":results, "scoring_masks":masks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)
                           + "\n", encoding="utf-8")
    print(json.dumps({"status":"passed", "datasets":len(results), "methods":len(main_ids),
                      "additional_controls":len(comparison_ids), "numerical_checks":checks}))


if __name__ == "__main__":
    main()
