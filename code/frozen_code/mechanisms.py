"""Gold-free R117 evidence mechanisms, frozen before their development runs.

Only input-pair texts and fixed candidate indices are used. Word weights, edge
fees, positive-token capacities, group proposal code and group fees are R117's.
The localization and chain hypotheses are in research/protocol.json.
"""
from collections import Counter
import math

import model

MODES = {
    "placement": dict(placement=True, chains=False, gap_multiplier=1),
    "chain": dict(placement=False, chains=True, gap_multiplier=1),
    "placement_chain": dict(placement=True, chains=True, gap_multiplier=1),
    "placement_chain_no_gap": dict(placement=True, chains=True, gap_multiplier=0),
}
CHAIN_ALTERNATIVES_PER_END = 4


def input_statistics(case):
    """Use the original R117 tokenizer, stopwords and pair-local weights."""
    tokens = [[model.tokenize(p["text"]) for p in case[s]] for s in ["old", "new"]]
    paragraphs = tokens[0] + tokens[1]
    freq = Counter(w for p in paragraphs for w in p if w not in model.STOP)
    df = Counter(w for p in paragraphs for w in set(p) if w not in model.STOP)
    total, pcount = sum(freq.values()), len(paragraphs)
    weights = {
        w: math.log2(1 + total / f) * math.log2(1 + pcount / df[w])
        / math.log2(1 + pcount / 2)
        for w, f in freq.items()
    }
    return tokens, weights


def build_evidence(case, candidates, mode="placement_chain"):
    if mode not in MODES:
        raise ValueError(f"Unknown evidence mechanism: {mode}")
    config = MODES[mode]
    tokens, weights = input_statistics(case)
    capacities = {
        (s, p, t): 1
        for s, side in enumerate(tokens)
        for p, words in enumerate(side)
        for t in range(len(words))
    }
    fee = math.log2((1 + len(case["old"])) * (1 + len(case["new"])))
    items = []
    for i, j in candidates:
        a, b = tokens[0][i], tokens[1][j]
        runs = []
        for u, v, length in model.maximal_runs(a, b):
            mass = sum(weights.get(w, 0.0) for w in a[u:u + length])
            if mass > 0:
                runs.append(dict(u=u, v=v, length=length, mass=mass))
        if config["chains"]:
            from chain_witnesses import enumerate_chains
            witnesses = enumerate_chains(
                runs, len(a), len(b), placement=config["placement"],
                gap_multiplier=config["gap_multiplier"],
                k=CHAIN_ALTERNATIVES_PER_END,
            )
        else:
            witnesses = []
            for k, r in enumerate(runs):
                location = math.log2((len(a) - r["length"] + 1)
                                     * (len(b) - r["length"] + 1))
                witnesses.append(dict(
                    run_indices=[k], mass=r["mass"], location_bits=location,
                    gap_bits=0.0, gain=r["mass"] - location,
                    old_extent=r["length"], new_extent=r["length"],
                ))
        for witness in witnesses:
            if witness["gain"] <= 0:
                continue
            matched = [runs[k] for k in witness["run_indices"]]
            old_positions, new_positions, words = [], [], []
            for r in matched:
                u, v, length = r["u"], r["v"], r["length"]
                for offset in range(length):
                    w = a[u + offset]
                    if w not in model.STOP:
                        old_positions.append(u + offset)
                        new_positions.append(v + offset)
                    words.append(w)
            assert len(old_positions) == len(set(old_positions))
            assert len(new_positions) == len(set(new_positions))
            assert all(a[u] == b[v] for u, v in zip(old_positions, new_positions))
            first, last = matched[0], matched[-1]
            items.append({
                "edge": (i, j), "gain": witness["gain"], "upper": 1, "integer": 1,
                "resources": [(0, i, p) for p in old_positions]
                             + [(1, j, p) for p in new_positions],
                "old_counted_positions": old_positions,
                "new_counted_positions": new_positions,
                "old_span": [first["u"], last["u"] + last["length"]],
                "new_span": [first["v"], last["v"] + last["length"]],
                "words": words,
                "matched_runs": [dict(r) for r in matched],
                "matched_weight": witness["mass"],
                "location_bits": witness["location_bits"],
                "gap_bits": witness["gap_bits"],
                "old_extent": witness["old_extent"],
                "new_extent": witness["new_extent"],
                "run_count": len(matched), "mechanism": mode,
            })
    return {
        "items": items, "capacities": capacities, "fee": fee,
        "representation": mode,
        "token_counts": [[len(p) for p in side] for side in tokens],
        "mechanism_config": dict(config, chain_alternatives_per_end=CHAIN_ALTERNATIVES_PER_END),
    }
