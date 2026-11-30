"""Evaluate links and exact linked components with a reference-only group mask."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "code"))
import metrics


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def components_by_case(edges):
    """Disconnected document pairs can be decomposed independently, exactly."""
    by_case = defaultdict(set)
    for edge in edges:
        by_case[edge[0]].add(edge)
    parts, index = [], {}
    for cid in sorted(by_case):
        local_index, local_parts = metrics.components(by_case[cid])
        offset = len(parts)
        index.update({node: offset + group for node, group in local_index.items()})
        parts.extend(local_parts)
    return index, parts


def evaluate(predictions, reference):
    if predictions.get("status") != "complete":
        raise ValueError("Cannot score incomplete predictions.")
    ids = reference["case_ids"]
    if len(ids) != len(set(ids)) or set(ids) != set(predictions["records"]):
        raise ValueError("Prediction and reference case IDs must match exactly.")
    gold = {tuple(e) for e in reference["adopted_edges"]}
    uncertain = {tuple(e) for e in reference.get("uncertain_edges", [])}
    if gold & uncertain:
        raise ValueError("Confirmed and unresolved references must be disjoint.")
    if any(len(e) != 3 or e[0] not in ids for e in gold | uncertain):
        raise ValueError("Reference edges must be [case_id, old_id, new_id].")
    pred = set()
    for cid, record in predictions["records"].items():
        if record.get("status") != "ok":
            raise ValueError("Failed case: " + cid)
        edges = [tuple(e) for e in record["edges"]]
        if len(edges) != len(set(edges)) or any(len(e) != 2 for e in edges):
            raise ValueError("Predicted edges must be unique [old_id, new_id] pairs.")
        pred.update((cid, *e) for e in edges)
    direct = {(r["case_id"], r["side"], r["paragraph_id"])
              for r in reference.get("evaluation_exclusions", [])}
    if any(c not in ids or s not in {"old", "new"} for c, s, p in direct):
        raise ValueError("Invalid exclusion case or side.")
    seeds = direct | {(c, side, p) for c, o, n in uncertain
                      for side, p in (("old", o), ("new", n))}
    blocked = set(seeds)
    for nodes, _ in components_by_case(gold | uncertain)[1]:
        if nodes & seeds:
            blocked.update(nodes)
    allowed = lambda e: ((e[0], "old", e[1]) not in blocked
                         and (e[0], "new", e[2]) not in blocked)
    filtered_pred = {e for e in pred if allowed(e)}
    filtered_gold = {e for e in gold if allowed(e)}
    original_groups = reference.get("reference_groups")
    if original_groups is not None:
        required_sets = {frozenset(map(tuple, g["edges"])) for g in original_groups}
        if required_sets != metrics.union_parts(gold) or len(required_sets) != len(original_groups):
            raise ValueError("Reference groups must partition confirmed connected components.")
        groups = [g for g in original_groups if all(allowed(tuple(e)) for e in g["edges"])]
    else:
        groups = []
        for index, (_, edges) in enumerate(components_by_case(filtered_gold)[1]):
            old = sorted({e[1] for e in edges})
            new = sorted({e[2] for e in edges})
            kind = ("one_to_one" if len(old) == len(new) == 1 else
                    "split" if len(old) == 1 else "merge" if len(new) == 1 else "regroup")
            groups.append({"group_id": "group-" + str(index), "case_id": next(iter(edges))[0],
                           "old_ids": old, "new_ids": new, "edges": sorted(edges), "kind": kind})
    result = metrics.score(filtered_pred, filtered_gold, groups, components_by_case, metrics.union_parts)
    true_by_case = Counter(e[0] for e in filtered_pred & filtered_gold)
    false_by_case = Counter(e[0] for e in filtered_pred - filtered_gold)
    missing_by_case = Counter(e[0] for e in filtered_gold - filtered_pred)
    result.update({"status": "complete", "document_pairs": len(ids),
                   "mask": {"input_exclusion_nodes": len(direct), "unresolved_edges": len(uncertain),
                            "excluded_nodes": len(blocked),
                            "excluded_reference_edges": len(gold - filtered_gold),
                            "excluded_prediction_edges": len(pred - filtered_pred)},
                   "scope": "Linked components only; isolated insertions and deletions are not scored.",
                   "group_counts": dict(Counter(g["kind"] for g in groups)),
                   "per_document_counts": {
                       cid: {"tp":true_by_case[cid], "fp":false_by_case[cid], "fn":missing_by_case[cid]}
                       for cid in ids}})
    return result


def main():
    parser = argparse.ArgumentParser(description="Score frozen predictions after inference.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new file.")
    result = evaluate(read(args.predictions), read(args.reference))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
                           + "\n", encoding="utf-8")
    print(json.dumps(result["edge_metrics"]))


if __name__ == "__main__":
    main()
