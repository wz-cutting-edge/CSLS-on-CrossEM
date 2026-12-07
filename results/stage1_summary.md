# Stage 1 summary (WD-H)

> **Pilot:** Smaller WD-H subset with the **same CLIP-FT recipe** as Stage~2. Stage~2 remains the confirmatory full-data run.

| Seed | Cosine F1 | Mean ΔF1 (CSLS−cos) | ΔF1 std | Best CSLS F1 | Hub FP cos | Hub FP CSLS |
|------|-----------|---------------------|---------|--------------|------------|-------------|
| 42 | 0.9662 | -0.0032 | 0.0019 | 0.9657 | 20 | 17 |

## Across seeds (primary)

- n_seeds: 1
- Cosine F1: 0.9662 ± 0.0000
- Mean CSLS−cosine ΔF1: -0.0032 ± 0.0000

## Per-seed detail

### Seed 42
- Cosine: P=0.9604743083003953 R=0.972 F1=0.9662027833001987 theta=0.45 ms/1k=2.185799996368587
- **Mean CSLS−cosine ΔF1** over bank runs: -0.0032 (std 0.0019, n=10)
- Best CSLS (secondary): P=0.9595261599210266 R=0.972 F1=0.9657228017883756 k=5 theta=-0.23003109296162916 bank=1000 score_space=raw_csls ms/1k=24.0936500049429
- Best-run ΔF1: -0.0004799815118231576 bootstrap CI=[-0.005874270072358098, 0.004635761247891129]
- Hub FP (NN-to-hub): cosine=20 CSLS=17 share cos=0.5 csls=0.4146341463414634
- Bank entity-id map coverage (expect ~0 under entity splits): {'text_mapped_frac': 0.0, 'image_mapped_frac': 0.0, 'either_mapped_frac': 0.0}

## Paper-unspecified choices


## Batching

```json
{'micro_batch_size': 128, 'effective_batch_size': 128, 'loader_batch_size': 128, 'grad_accumulation_steps': 1, 'use_grad_cache': False, 'contrastive_batch_size': 128, 'gradient_checkpointing': False, 'fp16': True, 'lr_sigma': 0.001, 'lr_tau': 0.001, 'lr_tau_freeze': 0.0001, 'tau_init': 0.2, 'tau_min': 0.01, 'tau_max': 1.0, 'early_stop_only_after_unfreeze': True, 'clip_contrastive': 'positives_only'}
```
