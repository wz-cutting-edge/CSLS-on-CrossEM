# Results snapshots

Committed copies of experiment summaries (full checkpoints/embeddings stay local under `outputs/`).

| File | Notes |
|------|--------|
| `stage0_summary.md` | Fair pilot (500/200/200), matched scoring protocol |
| `stage1_summary.md` | Fair pilot (3000/1000/1000), matched scoring protocol |
| `stage2_summary.md` / `.json` | Confirmatory full WD-H, seeds 42 & 43 |
| `tables.tex` | LaTeX tables synced to the fair scoring re-run |

**Takeaway:** Under the matched protocol (shared `sigmoid(·/τ)` + adaptive grids; best CSLS by val F1), mean CSLS−cosine ΔF1 is negative at all stages (Stage 2 ≈ −0.014). Earlier near-zero / positive CSLS gains came from an asymmetric raw-CSLS threshold path or under-trained pilots.

Scoring/hubness were re-run after the code audit; CLIP-FT weights are the existing Stage checkpoints (training-loop audit fixes apply on the next retrain).
