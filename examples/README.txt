These are original synthetic fixtures, not Re3-Sci or ARIES documents.
They are not experiments reported in the paper.

inputs.json demonstrates the ordered-paragraph inference schema. It has eight
cases: identity, split, merge, regroup, normalized equation-reference recovery,
unrelated content, an empty pair, and a one-sided insertion.

reference.json and expected_edges.json are for testing after inference. The
inference command accepts only inputs.json, never either reference file.
All paragraph sentences were created solely for these smoke fixtures.

Run from the repository root:
  python -m pip install -r code/requirements.txt
  python scripts/self_check.py
  python scripts/run_alignment.py --inputs examples/inputs.json --output outputs/predictions.json
  python scripts/score_alignment.py --predictions outputs/predictions.json --reference examples/reference.json --output outputs/scores.json
  python scripts/reproduce_tables.py --output outputs/recomputed_tables.json

Output files must not already exist.
Exact component recovery excludes isolated insertion/deletion nodes, matching
the linked-component metric in the paper. With no supplied reference_groups,
the scorer derives component types from the confirmed link graph and reports
one-to-one relations together, without inferring unchanged text labels.

The reproduce_tables command uses the separately archived frozen benchmark
prediction edges and reference masks in results/. It rescales nothing and reruns
no inference. It recomputes both main tables, the competition/control table,
per-document TP/FP/FN, and the paired bootstrap intervals using the recorded
resampling order. These checks are separate from the eight synthetic fixtures.
