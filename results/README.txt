ECPA evaluation results and frozen alignment graphs

These files support rescoring the reported 203-pair Re3-Sci test and
330-pair ARIES generalization experiments from frozen outputs. The seven
main methods and two competition controls are included. No paragraph
text, paper PDF, reviewer response, or audit quotation is included.
This package supports result rescoring; reproducing inference requires
the licensed inputs and the evaluated method implementations.

Format: evaluation/manifest.json lists dataset and method file paths.
Paths there are relative to evaluation/. Edges use [old_id,new_id].
Reference edges use [case_id,old_id,new_id]. Prediction files contain
raw, unfiltered outputs. Apply the reference-only final whole-group mask
after inference to both predictions and confirmed reference edges.
Uncertain reference edges define excluded scope, not verified negatives.
paragraph_ids.json lists the input node IDs, without text. ARIES IDs refer
to the corrected representation and are not direct original S2ORC indices.

Link metrics pool TP/FP/FN across documents. Component recovery requires
exact recovery of every edge incident to the reference component, with
no extra external connection. 1:1 includes unchanged and modified pairs.
CGR pools splits, merges and many-to-many regroups; isolated additions
and deletions are not included. main_results.json stores fractions.
Bootstrap configuration, intervals and exact document order are in
bootstrap.json; per_document_counts.json supplies rescoring counts.
Count-matched pruning matches the core edge count, not the final output size.
Its file identifier Core-count_Top-K preserves the archived experiment key.

Data attribution and licenses

Re3-Sci: Qian Ruan, Ilia Kuznetsov and Iryna Gurevych (2024),
Re3: A Holistic Framework and Dataset for Modeling Collaborative Document
Revision. https://doi.org/10.18653/v1/2024.acl-long.255
Source: https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/4300
Data license: CC BY-NC 4.0, https://creativecommons.org/licenses/by-nc/4.0/
The source data ZIP includes this license; the original project's code
license is separate. Retain attribution and noncommercial terms when
redistributing derived Re3-Sci annotations. Local changes complete
paragraph correspondence and correct reference links; the ECPA split is
not the original Re3 task split. No endorsement by Re3 authors is implied.

Contains information from ARIES, by Mike D'Arcy, Alexis Ross, Erin
Bransom, Bailey Kuehl, Jonathan Bragg, Tom Hope and Doug Downey (2024),
made available under the ODC Attribution License (ODC-BY 1.0).
Source: https://github.com/allenai/aries
Paper: https://doi.org/10.18653/v1/2024.acl-long.377
License: https://opendatacommons.org/licenses/by/1-0/
Local changes repair extraction/segmentation, review paragraph
correspondence and apply a frozen reference-defined scoring mask.
ODC-BY governs database rights; it does not grant rights in individual
paper full texts. The code's Apache 2.0 license is separate.

The license texts are retained in licenses/. Any code license at the
repository root does not replace the above dataset licenses. Original
datasets are provided as-is under their license warranty disclaimers.
