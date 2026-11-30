# ECPA

**Evidence Competition for Paragraph Alignment in Collaborative Revision**

ECPA aligns paragraphs between document revisions. It jointly selects paragraph
links and retained text spans under occurrence-capacity constraints and a
per-link activation cost. Distinct passages can support splits, merges, and
regroups. Three anchored completion stages recover short-paragraph correspondences.

This repository contains the frozen algorithm, a portable inference entry point,
synthetic examples, evaluation code, and the records used to reproduce the
paper's result tables. R117_STANDARD_20261120 is the internal identifier of the
frozen implementation published as ECPA.

## Run ECPA

The checked environment is Python 3.13 with the dependencies pinned in
code/requirements.txt.

~~~bash
python -m pip install -r code/requirements.txt
python scripts/self_check.py
python scripts/run_alignment.py --inputs examples/inputs.json --output outputs/predictions.json
python scripts/score_alignment.py --predictions outputs/predictions.json --reference examples/reference.json --output outputs/scores.json
~~~

Inference takes ordered old and revised paragraphs. Reference links are supplied
only to the separate scoring command. See examples/inputs.json for the input
format and examples/README.txt for the synthetic cases. Output paths must not
already exist.

The examples exercise one-to-one alignment, splits, merges, regroups, normalized
equation-reference recovery, and empty or unrelated inputs. They are software
checks, separate from the paper's benchmark results.

## Reproduce the reported tables

~~~bash
python scripts/reproduce_tables.py --output outputs/recomputed_tables.json
~~~

The evaluation material covers the 203-pair Re3-Sci test set and all 330 ARIES
pairs. It contains paragraph identifiers, reference links, scoring exclusions,
and frozen predictions. Recomputing scores from these records does not rerun the
alignment algorithms. The benchmark paper texts are obtained from the upstream
datasets under their own terms; they are not bundled here.

| Dataset | ECPA link F1 (%) | ECPA complex-group recovery (%) |
| --- | ---: | ---: |
| Re3-Sci test | 99.470 | 88.732 |
| ARIES generalization | 98.635 | 84.335 |

Re3-Sci uses 30 development pairs, 81 validation pairs, and 203 test pairs.
Corpus-wide mechanism diagnostics use all 314 Re3-Sci pairs and are separate
from the main test-set results. ARIES evaluates the frozen configuration across
datasets.

Complex-group recovery pools splits, merges, and regroups. A reference component
is recovered only when every reference link is present and no extra predicted
link touches it. Isolated insertion and deletion nodes are outside this
linked-component metric.

## Contents

- code/: frozen algorithm modules, active configuration, source hashes, and provenance.
- scripts/: inference, scoring, table reproduction, and synthetic checks.
- examples/: original synthetic paragraph pairs and expected links.
- results/: benchmark result tables and evaluation records with provenance.

The copied algorithm modules retain their original bytes. A portable wrapper
fills missing diagnostic fields for the optimizer's empty-variable return;
it preserves the empty alignment and the algorithm's link decisions.

## Dataset sources and attribution

- [Re3](https://aclanthology.org/2024.acl-long.255/) and its
  [official repository](https://github.com/UKPLab/re3).
- [ARIES](https://aclanthology.org/2024.acl-long.377/) and its
  [official repository](https://github.com/allenai/aries).

Derived evaluation data retain the applicable upstream terms and attribution.
See the notices and provenance supplied with results/ for the dataset-specific
licenses. NumPy and SciPy are installed as dependencies and are not vendored.
