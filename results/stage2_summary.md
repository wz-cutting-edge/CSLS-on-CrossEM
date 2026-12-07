# Stage 2 summary (WD-H)

> **Confirmatory:** Full WD-H (Table 1 counts). Primary CSLS metric is **mean F1 gain** over bank×k searches; “best CSLS” is chosen by **validation F1** only.

| Seed | Cosine F1 | Mean ΔF1 (CSLS−cos) | ΔF1 std | Best CSLS F1 | Hub FP cos | Hub FP CSLS |
|------|-----------|---------------------|---------|--------------|------------|-------------|
| 42 | 0.9650 | -0.0143 | 0.0101 | 0.9616 | 82 | 73 |
| 43 | 0.9638 | -0.0137 | 0.0104 | 0.9590 | 80 | 80 |

## Across seeds (primary)

- n_seeds: 2
- Cosine F1: 0.9644 ± 0.0009
- Mean CSLS−cosine ΔF1: -0.0140 ± 0.0005

## Per-seed detail

### Seed 42
- Cosine: P=0.957588609512269 R=0.9726153846153847 F1=0.9650435048084262 theta=0.5 ms/1k=2.868630771095363
- **Mean CSLS−cosine ΔF1** over bank runs: -0.0143 (std 0.0101, n=15)
- Best CSLS (val-selected): P=0.9556365846247341 R=0.9676923076923077 F1=0.9616266625898182 k=50 theta=0.05555555555555572 bank=1000 score_space=sigmoid(csls/tau) dev_f1=0.9638369598528961 ms/1k=27.2950615393571
- Best-run ΔF1: -0.0034168422186079406 bootstrap CI=[-0.006325116617620455, -0.0006670305134206534]
- Hub FP (NN-to-hub): cosine=82 CSLS=73 share cos=0.5857142857142857 csls=0.5
- Bank entity-id map coverage (expect ~0 under entity splits): {'text_mapped_frac': 0.0, 'image_mapped_frac': 0.0, 'either_mapped_frac': 0.0}

### Seed 43
- Cosine: P=0.9536144578313253 R=0.9741538461538461 F1=0.9637747336377472 theta=0.35000000000000003 ms/1k=2.007907695280245
- **Mean CSLS−cosine ΔF1** over bank runs: -0.0137 (std 0.0104, n=15)
- Best CSLS (val-selected): P=0.950983358547655 R=0.9670769230769231 F1=0.9589626239511824 k=50 theta=0.0555555555555558 bank=1000 score_space=sigmoid(csls/tau) dev_f1=0.963302752293578 ms/1k=29.853861537188866
- Best-run ΔF1: -0.004812109686564869 bootstrap CI=[-0.0076943312397894535, -0.0019769359830065255]
- Hub FP (NN-to-hub): cosine=80 CSLS=80 share cos=0.5194805194805194 csls=0.49382716049382713
- Bank entity-id map coverage (expect ~0 under entity splits): {'text_mapped_frac': 0.0, 'image_mapped_frac': 0.0, 'either_mapped_frac': 0.0}

## Paper-unspecified choices

- **lr_sigma**: 0.001
- **lr_tau_freeze**: 0.0001
- **lr_frozen_phase_params**: during freeze: tau@lr_tau_freeze, sigmas@min(lr_sigma,lr_tau_freeze); after unfreeze: tau@1e-3, backbone@1e-6
- **early_stopping**: best validation F1, patience 5, counted only after unfreeze; patience reset at unfreeze
- **tau_init**: 0.2
- **tau_parametrization**: sigmoid map into [0.01, 1.0] (legacy checkpoints: absolute+clamp)
- **max_grad_norm**: 1.0
- **scalar_weight_decay**: 0 for tau and Kendall log-sigma; backbone keeps 0.01
- **lr_schedule_at_unfreeze**: LambdaLR continues from global_step (no warmup restart)
- **clip_contrastive**: InfoNCE on positive pairs only; Kendall clip terms skipped if <2 positives
- **csls_selection**: best bank×k by validation F1 only
- **threshold_protocol**: cosine and CSLS: base grid + adaptive linspace over observed scores; shared sigmoid(·/tau)
- **text_template**: Person. {name}. {desc} (desc omitted if empty); truncated to ~400 chars then CLIP 77 tokens
- **image_preprocessing**: CLIPProcessor defaults (openai/clip-vit-base-patch32)
- **augmentation**: none
- **mixed_precision**: fp16_autocast
- **train_seeds**: [42, 43]
- **batching_note**: True batch 128 with fp16 on RTX 3070 8GB (no GradCache needed when micro==batch)

## Pair counts vs paper Table 1

- ok: True
- mismatch: {}

## Batching

```json
{'micro_batch_size': 128, 'effective_batch_size': 128, 'loader_batch_size': 128, 'grad_accumulation_steps': 1, 'use_grad_cache': False, 'contrastive_batch_size': 128, 'gradient_checkpointing': False, 'fp16': True, 'lr_sigma': 0.001, 'lr_tau': 0.001, 'lr_tau_freeze': 0.0001, 'tau_init': 0.2, 'tau_min': 0.01, 'tau_max': 1.0, 'early_stop_only_after_unfreeze': True, 'clip_contrastive': 'positives_only'}
```
