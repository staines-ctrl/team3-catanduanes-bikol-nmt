# Source and preparation provenance (important for an honest submission)

## Original provided code

- `scripts/historical/make_split_original_80_10_10.py` is the **original historical `make_split.py`** from the team's earlier corpus workflow. It creates an old **80/10/10** block-based split and expects the original status and translator-response exports. Its logic must **not** be cited as having produced the final 70/15/15 split.
- The original status/translator response files are **not** distributed here because they may expose translator codes/records and their redistribution rights have not been established.

## Reproduced from the actual final experiment / recorded audit

- `scripts/replay_reviewed_spelling_audit.py` recreates the 12 recorded reviewer-approved replacements from `data/source/catanduanes_standardized_split_before_review.csv` and `data/source/catanduanes_reviewed_replacement_audit.csv`. This is newly written replay code, *not* the lost original cleaning script. The replay was checked against the supplied reviewed CSV.
- `scripts/reproduce_final_70_15_15_split.py` is adapted from the **actual final Google Colab notebook's split cell**. It preserves the historical validation/test blocks, excludes 15 flagged training IDs, and produces 1,072/230/229 aligned records plus 2,144/460/458 direct pairs. It verifies against the exact CSV exports.
- `data/source/catanduanes_reviewed_spelling_rules.csv` documents review decisions, and `data/source/catanduanes_normalization_audit.csv` documents earlier normalization examples. Neither is executable proof of all initial cleaning steps.
- The **original full source cleaning/collection script for steps before the standardized CSV has not been recovered**. If the team still has its `.py`/`.ipynb` from their computer, add that actual file under `scripts/original_preprocessing/` with a note on its inputs and revision date.

## Replay verification commands

```bash
python scripts/replay_reviewed_spelling_audit.py
python scripts/reproduce_final_70_15_15_split.py
python train.py --check-data
```

**Do not claim** the historical split script produced the final experiment, that a reconstructed script was original, or that the raw translator submissions can be shared without permission.
