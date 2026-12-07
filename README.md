# CSLS on Cross-Modal Entity Matching (WD-H)

Small-scale study of **training-free CSLS** vs **cosine** scoring on frozen **CLIP-FT** embeddings for text–image entity matching on **WD-H** (WikiDiverse humans), following Lima & Ribeiro (ICEIS 2026) CLIP-FT where specified.

**Repo:** [wz-cutting-edge/CSLS-on-CrossEM](https://github.com/wz-cutting-edge/CSLS-on-CrossEM) · License: Apache-2.0

## Main finding

With a **shared paper-aligned CLIP-FT recipe** and a **matched scoring protocol** (both methods use `sigmoid(·/τ)`, the same adaptive threshold budget, and best CSLS chosen by **validation F1** only), **CSLS does not improve mean F1** over cosine—on fair pilots and on full WD-H it is slightly worse:

| Stage | Role | Cosine F1 | Mean CSLS − cosine ΔF1 |
|-------|------|-----------|-------------------------|
| 0 | Fair pilot (500/200/200) | 0.958 | **−0.0047** |
| 1 | Fair pilot (3000/1000/1000) | 0.966 | **−0.0127** |
| 2 | Confirmatory (Table 1 scale, seeds 42 & 43) | **0.964 ± 0.001** | **≈ −0.014** |

Stage 2 val-selected CSLS runs have paired bootstrap 95% CIs for ΔF1 that lie below 0. Some hub-related FPs (NN-to-hub) drop under CSLS, but F1 does not rise. Summaries and LaTeX tables: [`results/`](results/).

Reported numbers use existing CLIP-FT checkpoints with **re-run scoring/hubness** after the audit fixes below. Training-loop fixes (scheduler continuity, sigmoid-bounded τ, scalar WD=0, grad clip) apply to **future** retrainings.

> Early “CSLS helps” numbers from **old Stage 0/1 configs** or from an asymmetric raw-CSLS threshold path are obsolete and should not be cited.

## Method (short)

- **CLIP-FT:** OpenAI ViT-B/32, L2 embeds, `sigmoid(cos / τ)`, BCE + in-batch CLIP (positives only) with Kendall uncertainty weighting, freeze then backbone lr `1e-6`, AdamW, warmup 10%, true batch 128 + fp16.
- **CSLS:** `2·cos − r_img − r_txt` with a train-split reference bank; tune `k` and threshold on val; score space matched to cosine via `sigmoid(CSLS/τ)`.
- **Primary metric:** mean ΔF1 over bank×seed×k searches (not only the best CSLS config).
- **Hub FP:** nearest-bank-neighbor attraction to top-decile hubs; `N_k` excludes each query’s own bank slot.

### Audit fixes (code)

- Best CSLS pack selected by **dev F1** (no test leakage).
- Cosine and CSLS share threshold search budget; no raw-CSLS side path when cosine uses probabilities.
- LR schedule continues across unfreeze (no warmup restart).
- τ mapped into `[τ_min, τ_max]` via sigmoid (legacy checkpoints keep absolute+clamp).
- Weight decay 0 on τ / Kendall σ; grad clip 1.0; Kendall clip terms skipped if `<2` positives.
- Stable MD5 split offset for pair negatives; config fingerprint on embedding caches.

Paper-unspecified choices are recorded in `configs/stage2.yaml` and Stage 2 summaries.

## Setup

```bash
git clone https://github.com/wz-cutting-edge/CSLS-on-CrossEM.git
cd CSLS-on-CrossEM
python -m venv .venv
# Windows: .\.venv\Scripts\activate
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```

### Data (not in git)

1. Obtain MIMIC WikiDiverse (`WikiDiverse.tar`) from [pengfei-luo/MIMIC](https://github.com/pengfei-luo/MIMIC).
2. Extract and place `kb_entity.json` under `data/raw/wikidiverse_mimic/WikiDiverse/`.
3. Extract KB images into `data/images/wdh_kb/` (~19k human images used).
4. You may delete the `.tar` / `kb_image.zip` afterward to save disk.

```bash
mkdir -p data/raw/wikidiverse_mimic data/images/wdh_kb
tar -xf data/WikiDiverse.tar -C data/raw/wikidiverse_mimic
# unzip kb images into data/images/wdh_kb
```

## Run

```bash
python scripts/run_stage.py --stage 0   # fair pilot smoke
python scripts/run_stage.py --stage 1   # fair pilot medium
python scripts/run_stage.py --stage 2   # full WD-H (Table 1 pair counts)
```

Useful flags: `--skip-data`, `--skip-train`, `--seed 43`.

Outputs land in `outputs/stageN/` (gitignored). Lightweight copies of summaries (and `tables.tex`) are under `results/`.

## Layout

```
configs/stage{0,1,2}.yaml
scripts/run_stage.py          # orchestrator
scripts/build_wdh_pairs.py
scripts/train_clip_ft.py
scripts/cache_embeddings.py
scripts/evaluate_scoring.py
scripts/analyze_hubness.py
src/{data,models,scoring,eval,utils}/
results/                      # committed summary snapshots + tables.tex
```

## Stages

| Stage | Entities (train/dev/test) | Role |
|-------|---------------------------|------|
| 0 | 500 / 200 / 200 | Fair pilot (same recipe as Stage 2) |
| 1 | 3000 / 1000 / 1000 | Fair pilot (same recipe as Stage 2) |
| 2 | 9746 / 3248 / 3250 → 32,488 pairs | Confirmatory (paper Table 1) |

## Limitations

- Single GPU setup (RTX 3070 8GB); not an exact bit-for-bit Lima & Ribeiro reproduction.
- Negatives are cyclic within-split (easy); hubness may matter more with hard negatives.
- Pilots use smaller entity subsets; Stage 2 uses paper Table 1 pair counts.
- Current Stage 2 embeddings come from pre-audit training checkpoints; training-loop fixes await a full retrain.
