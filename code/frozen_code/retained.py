"""Frozen retained method: extent-conditioned localization, no fitted parameter.

This public function accepts one document pair and its fixed candidate index
pairs. It never reads labels, predicts by document IDs, or invokes a model/API.
Caller uses the unchanged R117 optimizer with use_groups=True.
"""
from mechanisms import build_evidence as _build

METHOD = "placement"
USE_GROUPS = True


def build_evidence(case, candidates):
    return _build(case, candidates, mode=METHOD)
