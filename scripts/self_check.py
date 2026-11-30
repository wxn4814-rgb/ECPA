"""Smoke-check inference, normalized recovery, empty cores, and group scoring."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "scripts"))
from score_alignment import evaluate


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    expected = read(ROOT / "examples/expected_edges.json")
    with tempfile.TemporaryDirectory(prefix="ecpa-smoke-") as temp:
        output = Path(temp) / "predictions.json"
        subprocess.run([sys.executable, "-B", str(ROOT / "scripts/run_alignment.py"),
                        "--inputs", str(ROOT / "examples/inputs.json"),
                        "--output", str(output)], check=True)
        predictions = read(output)
        assert {cid:r["edges"] for cid,r in predictions["records"].items()} == expected
        assert predictions["records"]["synthetic-normalized"]["completion_counts"]["normalized"] == 1
        assert predictions["compatibility"]["empty_core_metadata_fills"] == 3
        score = evaluate(predictions, read(ROOT / "examples/reference.json"))
        assert score["edge_metrics"]["f1"] == 1
        assert score["groups"]["complex"]["correct"] == 3
        assert score["groups"]["complex"]["complete_rate"] == 1
        # One missing link must break complete split recovery.
        damaged = json.loads(json.dumps(predictions))
        damaged["records"]["synthetic-split"]["edges"].pop()
        damaged_score = evaluate(damaged, read(ROOT / "examples/reference.json"))
        assert damaged_score["edge_metrics"]["fn"] == 1
        assert damaged_score["groups"]["split"]["correct"] == 0
        assert damaged_score["groups"]["complex"]["correct"] == 2
        # Unresolved endpoints close over confirmed+unresolved components before scoring.
        ref = {"case_ids":["mask"], "adopted_edges":[["mask","a","x"],["mask","b","y"]],
               "uncertain_edges":[["mask","a","y"]]}
        pred = {"status":"complete","records":{"mask":{"status":"ok",
                "edges":[["a","x"],["b","y"],["c","z"]]}}}
        masked = evaluate(pred, ref)
        assert masked["mask"]["excluded_nodes"] == 4
        assert masked["mask"]["excluded_reference_edges"] == 2
        assert masked["mask"]["excluded_prediction_edges"] == 2
        assert masked["edge_metrics"]["fp_vs_reference"] == 1
        for item in read(ROOT / "code/frozen_source_manifest.json")["files"]:
            assert hashlib.sha256((ROOT / "code" / item["path"]).read_bytes()).hexdigest() == item["sha256"]
        print(json.dumps({"self_check":"passed", "synthetic_cases":len(expected),
                          "confirmed_smoke_links":score["edge_metrics"]["reference_edges"],
                          "complex_groups":3, "normalized_recovery":True,
                          "empty_core_metadata_cases":3, "mask_and_exact_component_checks":True,
                          "environment":predictions["environment"]}))


if __name__ == "__main__":
    main()
