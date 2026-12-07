# Stage 0 summary (WD-H)

> **Pilot:** Smaller WD-H subset with the **same CLIP-FT recipe** as Stage~2. Stage~2 remains the confirmatory full-data run.

| Seed | Cosine F1 | Mean ΔF1 (CSLS−cos) | ΔF1 std | Best CSLS F1 | Hub FP cos | Hub FP CSLS |
|------|-----------|---------------------|---------|--------------|------------|-------------|
| 42 | 0.9582 | -0.0047 | 0.0000 | 0.9535 | 7 | 6 |

## Across seeds (primary)

- n_seeds: 1
- Cosine F1: 0.9582 ± 0.0000
- Mean CSLS−cosine ΔF1: -0.0047 ± 0.0000

## Per-seed detail

### Seed 42
- Cosine: P=0.9420289855072463 R=0.975 F1=0.9582309582309583 theta=0.7000000000000001 ms/1k=0.5870001041330397
- **Mean CSLS−cosine ΔF1** over bank runs: -0.0047 (std 0.0000, n=5)
- Best CSLS (val-selected): P=0.9330143540669856 R=0.975 F1=0.9535452322738386 k=5 theta=0.2632180792150191 bank=500 score_space=sigmoid(csls/tau) dev_f1=0.955 ms/1k=12.90650005103089
- Best-run ΔF1: -0.004685725957119691 bootstrap CI=[-0.018087113720024216, 0.008237613680691543]
- Hub FP (NN-to-hub): cosine=7 CSLS=6 share cos=0.5833333333333334 csls=0.42857142857142855
- Bank entity-id map coverage (expect ~0 under entity splits): {'text_mapped_frac': 0.0, 'image_mapped_frac': 0.0, 'either_mapped_frac': 0.0}

## Paper-unspecified choices


## Batching

```json
{'micro_batch_size': 128, 'effective_batch_size': 128, 'loader_batch_size': 128, 'grad_accumulation_steps': 1, 'use_grad_cache': False, 'contrastive_batch_size': 128, 'gradient_checkpointing': False, 'fp16': True, 'lr_sigma': 0.001, 'lr_tau': 0.001, 'lr_tau_freeze': 0.0001, 'tau_init': 0.2, 'tau_min': 0.01, 'tau_max': 1.0, 'early_stop_only_after_unfreeze': True, 'clip_contrastive': 'positives_only'}
```
