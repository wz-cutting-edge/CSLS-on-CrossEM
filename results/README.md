# Results snapshots

Committed copies of experiment summaries (full checkpoints/embeddings stay local under `outputs/`).

| File | Notes |
|------|--------|
| `stage0_summary.md` | Pilot (historical run; hub FP used broken entity-id metric → 0) |
| `stage1_summary.md` | Pilot (historical run; same caveat) |
| `stage2_summary.md` / `.json` | **Confirmatory** full WD-H, seeds 42 & 43, paper-aligned CLIP-FT |

**Takeaway:** On Stage 2, mean CSLS−cosine ΔF1 ≈ 0 across seeds. Pilot CSLS gains are not confirmatory.
