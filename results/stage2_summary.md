# Stage 2 summary (WD-H)

> **Confirmatory:** Full WD-H (Table 1 counts). Primary CSLS metric is **mean F1 gain** over bank×k searches; “best CSLS” is secondary.

| Seed | Cosine F1 | Mean ΔF1 (CSLS−cos) | ΔF1 std | Best CSLS F1 | Hub FP cos | Hub FP CSLS |
|------|-----------|---------------------|---------|--------------|------------|-------------|
| 42 | 0.9650 | -0.0011 | 0.0008 | 0.9653 | 95 | 95 |
| 43 | 0.9638 | -0.0010 | 0.0006 | 0.9643 | 94 | 79 |

## Across seeds (primary)

- n_seeds: 2
- Cosine F1: 0.9644 ± 0.0009
- Mean CSLS−cosine ΔF1: -0.0011 ± 0.0000

## Per-seed detail

### Seed 42
- Cosine: P=0.957588609512269 R=0.9726153846153847 F1=0.9650435048084262 theta=0.5 ms/1k=1.9029384622207055
- **Mean CSLS−cosine ΔF1** over bank runs: -0.0011 (std 0.0008, n=15)
- Best CSLS (secondary): P=0.955944477972239 R=0.9747692307692307 F1=0.9652650822669104 k=10 theta=-0.2210531499650743 bank=6000 score_space=raw_csls ms/1k=108.15940000331746
- Best-run ΔF1: 0.0002215774584842789 bootstrap CI=[-0.0022329272236875195, 0.0028862387810464985]
- Hub FP (NN-to-hub): cosine=95 CSLS=95 share cos=0.6785714285714286 csls=0.6506849315068494
- Bank entity-id map coverage (expect ~0 under entity splits): {'text_mapped_frac': 0.0, 'image_mapped_frac': 0.0, 'either_mapped_frac': 0.0}

### Seed 43
- Cosine: P=0.9536144578313253 R=0.9741538461538461 F1=0.9637747336377472 theta=0.35000000000000003 ms/1k=2.0226461571068146
- **Mean CSLS−cosine ΔF1** over bank runs: -0.0010 (std 0.0006, n=15)
- Best CSLS (secondary): P=0.9603295697284101 R=0.9683076923076923 F1=0.9643021296154436 k=5 theta=-0.20873512162102592 bank=3000 score_space=raw_csls ms/1k=55.7788307688987
- Best-run ΔF1: 0.0005273959776963544 bootstrap CI=[-0.0021221389674185463, 0.0031973872141699464]
- Hub FP (NN-to-hub): cosine=94 CSLS=79 share cos=0.6103896103896104 csls=0.6076923076923076
- Bank entity-id map coverage (expect ~0 under entity splits): {'text_mapped_frac': 0.0, 'image_mapped_frac': 0.0, 'either_mapped_frac': 0.0}

## Paper-unspecified choices

- **lr_sigma**: 0.001
- **lr_tau_freeze**: 0.0001
- **lr_frozen_phase_params**: during freeze: tau@lr_tau_freeze, sigmas@min(lr_sigma,lr_tau_freeze); after unfreeze: tau@1e-3, backbone@1e-6
- **early_stopping**: best validation F1, patience 5, counted only after unfreeze; patience reset at unfreeze
- **tau_init**: 0.2
- **tau_clamp**: [0.01, 1.0] on effective tau used in logits
- **clip_contrastive**: InfoNCE on positive pairs only (never treat EM negatives as CLIP matches)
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
