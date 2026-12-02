# What training/preparation actually produced the final model?

- **Old 80/10/10 step:** original team `make_split.py` is preserved in `scripts/historical/`. It was part of earlier corpus development and is **not** the final experiment split.
- **Reviewed corrections:** 12 recorded sentence corrections can be replayed from before/after source files via `scripts/replay_reviewed_spelling_audit.py`. The *original* cleaning program was not among the files provided; replay is newly reconstructed from records.
- **Final 70/15/15:** 1,690 standardized rows → 1,546 complete alignments → exclude 15 flagged training IDs → 1,531 aligned rows → 1,072/230/229 block-isolated train/val/test rows. This is reproducible with `scripts/reproduce_final_70_15_15_split.py` and the exact final Colab notebook.
- **Final model:** fresh `google/byt5-small` + rank-32 LoRA trained with FP32 and EOS 2× weighted loss. Training ran in Colab T4 and selected continuation epoch 3 by validation chrF++ (tie-break BLEU). Outputs are archived in `results/`.
- **Historical experiments:** original direct-only, sequential English-first, English-with-direct-rehearsal and targeted continuation on an earlier split are in `notebooks/experiments/`. Scores from *different validation cohorts* must not be compared causally.
- **Model archive:** uploaded ZIP is a structurally valid ByT5 LoRA adapter but contains no run identity; compare to the actual Google Drive checkpoint before linking it as the selected final model.
