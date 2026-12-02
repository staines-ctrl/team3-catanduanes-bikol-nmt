# Team 3 · Catanduanes Bikol Neural Machine Translation

**Course:** CSTRACKC2 — Data Mining, BSCS 4C · A.Y. 2026–2027  
**Team:** Sta. Ines, John Martin; Vargas, Vincent Anthony  
**Model:** `google/byt5-small` + LoRA · **Directions:** Virac ↔ Pandan only

## Project summary

This repository contains our corpus preparation records, the executed Google Colab T4 notebook for the final leakage-safe 70/15/15 split, historical training experiments, a locally usable FastAPI translation application, and empirical results. It does not claim validated English translation or independent native-speaker verification.

| Final held-out 458 direction rows | Untuned ByT5 | LoRA fine-tuned |
|---|---:|---:|
| BLEU (higher better) | 1.2878 | **19.4060** |
| chrF++ (higher better) | 19.1786 | **46.8118** |
| TER (lower better) | 350.0642 | **65.1476** |

These are corpus metrics, not percentages of correct translations. The untuned model did not consistently terminate. The systematically benchmarked application latency exceeded the 300 ms target, although individual requests were sometimes faster.

## Repository map

| Path | Contents |
|---|---|
| `data/` | Frozen 70/15/15 split and direct-pair CSVs; flagged exclusions; historical test reference |
| `data/source/` | Standardized source before/after reviewer corrections, reviewed rules, and recorded audits |
| `scripts/replay_reviewed_spelling_audit.py` | Replays the 12 documented spelling replacements (newly reconstructed script) |
| `scripts/reproduce_final_70_15_15_split.py` | Replays the final notebook's leakage-safe split (not the old split) |
| `scripts/historical/make_split_original_80_10_10.py` | Earlier original `make_split.py` retained as historical source code |
| `notebooks/ByT5_70_15_15_Final_Colab_T4.ipynb` | **Exact notebook used for the final Colab experiment** |
| `notebooks/experiments/` | Earlier direct-only / English-assisted / sequential / targeted experiments |
| `train.py` | Standalone training runner adapted from final notebook (GPU run not independently verified) |
| `main.py`, `model_core.py`, `static/` | FastAPI Virac ↔ Pandan app and web interface |
| `results/` | Held-out scores, test predictions, train/validation history, API feedback evidence, measured latency, provisional 40-case analysis |
| `models/README.md` | Model adapter deployment and release instructions; weights are a separate release asset |
| `docs/` | GitHub steps, AI-use disclosure, privacy checklist, project slides, and provenance notes |

## Replay the data preparation

Install Python 3.12 and dependencies from `requirements.txt`. The data replay scripts require only `pandas`.

```bash
python -m pip install pandas
python scripts/replay_reviewed_spelling_audit.py
python scripts/reproduce_final_70_15_15_split.py
python train.py --check-data
```

The two preparation scripts were verified to reproduce the reviewed standardized CSV and 70/15/15 training exports. The original full upstream cleaning/collection script, if the team has it, belongs under `scripts/original_preprocessing/`. See `docs/provenance/PREPARATION_CODE_ORIGINS.md` for what was actually recovered vs newly reconstructed.

## Run the live translator

The selected model's **adapter weights must be provided separately** through a release. After checking adapter provenance, download the release ZIP and extract its `best_adapter/` contents into `models/best_adapter/`.

```bash
python -m pip install -r requirements.txt
python -m pip uninstall -y torchao
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` or `http://127.0.0.1:8000/docs`. The app requires the Hugging Face base model downloaded on first use; an NVIDIA GPU is recommended. The model is not an online hosted service by default. Feedback is stored locally in SQLite.

## Model training

**Authoritative training record:** `notebooks/ByT5_70_15_15_Final_Colab_T4.ipynb`; use Google Colab with T4, fresh LoRA initialization, FP32, rank 32, alpha 64, 21 foundation epochs (best at epoch 20) and 4 continuation epochs (best at epoch 3). Checkpoint selection used validation, never the test set. Exact best metrics and full manifest are under `results/`.

A derived command-line runner is included for instructor reproducibility, not as a claim of an independently verified replication:

```bash
python train.py --check-data
python train.py --out runs --smoke-test       # T4 or compatible CUDA GPU required
python train.py --out runs                    # long full GPU run (not yet independently rerun)
```

## Evidence, limitations, and ethics

- `results/` contains held-out baseline comparison, API 200 response, a SQLite feedback test, and measured latency for multiple input lengths. The Copy button was visible, but a click test was not independently established.
- `results/error_analysis_40_PROVISIONAL.csv` provides 40 traceable reference-based error candidates. These have **not** been certified by native speakers; avoid presenting tentative linguistic labels as definitive.
- `data/` contains speaker-created translations. Before making this repository **public**, confirm contributor sharing permissions and manually inspect the text for personal information. Automated checks do not replace consent.
- Do not upload passwords, cookies, `.env`, SQLite feedback databases, personal trainer/translator codes, or private data collection forms.
- An original full upstream cleaning script has not been verified; the recovered old block-based splitter, replay script, and replacement audit are clearly differentiated.
- AI-assisted notebook/code creation and debugging must be disclosed in the written report; see `docs/AI_DISCLOSURE.md`.

## Publishing and submission

**Repository URL:** `[ADD ACTUAL GITHUB REPOSITORY URL]`  
**Adapter release URL:** `[ADD ACTUAL RELEASE LINK AFTER VERIFYING CHECKPOINT]`

Use `docs/GITHUB_SETUP.md` to publish. A separate 2,000–2,500-word report with Sections 1–7 and Appendices A/B/C is submitted to the LMS as `Team3_StaInes_Vargas_Capstone_Report.docx`. The report contains student IDs, so it is intentionally not placed in this repository. Only use true commit dates and messages in Appendix B.
