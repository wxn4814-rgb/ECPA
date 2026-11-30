"""Portable ECPA inference; reference labels are not an input.

The copied algorithm modules remain byte-identical to R117_STANDARD_20261120.
Only missing diagnostics in the optimizer's zero-variable return are filled.
"""
from pathlib import Path
from collections import defaultdict
import argparse
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
sys.dont_write_bytecode = True


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def check_input(cases):
    if not isinstance(cases, list):
        raise ValueError("Input must be a JSON list of document pairs.")
    ids = []
    for case in cases:
        if not isinstance(case, dict) or set(case) != {"case_id", "old", "new"}:
            raise ValueError("Each case needs exactly case_id, old, and new.")
        if not isinstance(case["case_id"], str) or not case["case_id"]:
            raise ValueError("case_id must be a nonempty string.")
        ids.append(case["case_id"])
        for side in ("old", "new"):
            if not isinstance(case[side], list):
                raise ValueError("old and new must be ordered paragraph lists.")
            seen = set()
            for paragraph in case[side]:
                if not isinstance(paragraph, dict) or set(paragraph) != {"id", "text"}:
                    raise ValueError("Each paragraph needs exactly id and text.")
                if not isinstance(paragraph["id"], str) or not paragraph["id"]:
                    raise ValueError("Paragraph IDs must be nonempty strings.")
                if not isinstance(paragraph["text"], str):
                    raise ValueError("Paragraph text must be a string.")
                if paragraph["id"] in seen:
                    raise ValueError("Paragraph IDs must be unique within a side.")
                seen.add(paragraph["id"])
    if len(ids) != len(set(ids)):
        raise ValueError("case_id values must be unique.")


def initialize():
    for name in ("variant", ""):
        sys.path.insert(0, str(CODE / name))
    import final_model as fm
    import normalized_short as ns
    import attach_short as ats
    config = load_json(CODE / "configuration.json")
    if not (fm.CONFIG == config["core"] and ns.PARAMETERS == config["normalized_recovery"]
            and ats.PARAMETERS == config["residual_attachment"]):
        raise ValueError("Code and documented frozen configuration differ.")
    manifest = load_json(CODE / "frozen_source_manifest.json")
    for entry in manifest["files"]:
        digest = hashlib.sha256((CODE / entry["path"]).read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            raise ValueError("Frozen source hash mismatch: " + entry["path"])
    original_solve = fm.optimizer.solve
    compatibility = {"empty_core_metadata_fills": 0}

    def solve_with_complete_metadata(case, evidence, use_groups=True, time_limit=120):
        result = original_solve(case, evidence, use_groups=use_groups, time_limit=time_limit)
        if "group_charge" not in result:
            # The original no-variable result is already the empty optimal graph.
            # Fill diagnostics only; no links, gains, costs, or constraints change.
            potential = defaultdict(float)
            for item in evidence["items"]:
                potential[tuple(item["edge"])] += item["gain"] * item["upper"]
            assert not use_groups and not result["edges"] and not result["traces"]
            assert not any(value > evidence["fee"] for value in potential.values())
            result.update(group_charge=0, group_proposals=0, fee=evidence["fee"],
                          variables=0, evidence_items=0)
            compatibility["empty_core_metadata_fills"] += 1
        return result

    fm.optimizer.solve = solve_with_complete_metadata
    return fm, ns, ats, compatibility


def predict(case, fm, ns, ats):
    base = fm.predict_case(case)
    positions = {side: {p["id"]: i for i, p in enumerate(case[side])}
                 for side in ("old", "new")}
    base_edges = {(positions["old"][o], positions["new"][n]) for o, n in base["edges"]}
    recovery = ns.restore(case, base_edges)
    attachment = ats.restore(case, base_edges, recovery)
    names = lambda edges: sorted([case["old"][i]["id"], case["new"][j]["id"]]
                                for i, j in edges)
    return {"status": "ok", "core_edges": base["core_edges"],
            "base_edges": base["edges"], "normalized_edges": names(recovery["edges"]),
            "edges": names(attachment["edges"]), "candidate_count": base["candidate_count"],
            "core_diagnostics": base["diagnostics"],
            "completion_counts": {"identity_or_literal": len(base["additions"]),
                                  "normalized": len(recovery["additions"]),
                                  "residual_attachment": len(attachment["additions"]),
                                  "replaced_normalized": len(attachment["replaced_free_additions"])}}


def main():
    parser = argparse.ArgumentParser(description="Run the frozen complete ECPA algorithm.")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new file.")
    # Launch once with the hash seed and native thread count set before imports.
    if os.environ.get("_ECPA_PORTABLE_DETERMINISTIC") != "1":
        import subprocess
        env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
                   _ECPA_PORTABLE_DETERMINISTIC="1")
        return subprocess.call([sys.executable, "-B", str(Path(__file__).resolve()),
                                "--inputs", str(args.inputs.resolve()),
                                "--output", str(args.output.resolve())], env=env,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    cases = load_json(args.inputs)
    check_input(cases)
    fm, ns, ats, compatibility = initialize()
    import numpy
    import scipy
    records = {case["case_id"]: predict(case, fm, ns, ats) for case in cases}
    result = {"status": "complete", "method": "ECPA", "standard_id": "R117_STANDARD_20261120",
              "input_sha256": hashlib.sha256(args.inputs.read_bytes()).hexdigest(),
              "records": records, "references_used": False, "external_model_calls": 0,
              "compatibility": compatibility,
              "environment": {"python": sys.version.split()[0],
                              "numpy": numpy.__version__, "scipy": scipy.__version__}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
                           + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "document_pairs": len(records),
                      "predicted_links": sum(len(r["edges"]) for r in records.values()),
                      **compatibility}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
