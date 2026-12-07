# Stage 1 summary (WD-H)

> **Pilot:** Smaller WD-H subset with the **same CLIP-FT recipe** as Stage~2. Stage~2 remains the confirmatory full-data run.

| Seed | Cosine F1 | Mean ΔF1 (CSLS−cos) | ΔF1 std | Best CSLS F1 | Hub FP cos | Hub FP CSLS |
|------|-----------|---------------------|---------|--------------|------------|-------------|
| 42 | 0.9662 | -0.0127 | 0.0064 | 0.9591 | 22 | 19 |

## Across seeds (primary)

- n_seeds: 1
- Cosine F1: 0.9662 ± 0.0000
- Mean CSLS−cosine ΔF1: -0.0127 ± 0.0000

## Per-seed detail

### Seed 42
- Cosine: P=0.9595660749506904 R=0.973 F1=0.9662363455809335 theta=0.4444392802698663 ms/1k=2.1147500083316118
- **Mean CSLS−cosine ΔF1** over bank runs: -0.0127 (std 0.0064, n=10)
- Best CSLS (val-selected): P=0.9562624254473161 R=0.962 F1=0.959122632103689 k=50 theta=0.05 bank=1000 score_space=sigmoid(csls/tau) dev_f1=0.962037962037962 ms/1k=28.58245000243187
- Best-run ΔF1: -0.007113713477244543 bootstrap CI=[-0.012062960758189403, -0.002529035765800438]
- Hub FP (NN-to-hub): cosine=22 CSLS=19 share cos=0.5365853658536586 csls=0.4318181818181818
- Bank entity-id map coverage (expect ~0 under entity splits): {'text_mapped_frac': 0.0, 'image_mapped_frac': 0.0, 'either_mapped_frac': 0.0}

## Paper-unspecified choices


## Batching

```json
{'micro_batch_size': 128, 'effective_batch_size': 128, 'loader_batch_size': 128, 'grad_accumulation_steps': 1, 'use_grad_cache': False, 'contrastive_batch_size': 128, 'gradient_checkpointing': False, 'fp16': True, 'lr_sigma': 0.001, 'lr_tau': 0.001, 'lr_tau_freeze': 0.0001, 'tau_init': 0.2, 'tau_min': 0.01, 'tau_max': 1.0, 'early_stop_only_after_unfreeze': True, 'clip_contrastive': 'positives_only'}
```
