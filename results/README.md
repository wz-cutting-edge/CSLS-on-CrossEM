# Results snapshots

Committed copies of experiment summaries (full checkpoints/embeddings stay local under `outputs/`).

| File | Notes |
|------|--------|
| `stage0_summary.md` | Fair pilot (500/200/200), same CLIP-FT recipe as Stage 2 |
| `stage1_summary.md` | Fair pilot (3000/1000/1000), same CLIP-FT recipe as Stage 2 |
| `stage2_summary.md` / `.json` | Confirmatory full WD-H, seeds 42 & 43 |

**Takeaway:** With the aligned CLIP-FT recipe, mean CSLS−cosine ΔF1 is ≈0 (or slightly negative) at all stages. Earlier “CSLS helps” pilot numbers came from under-trained / old-config runs.
