#!/usr/bin/env python3
"""Orchestrate a WD-H stage: data -> train -> cache -> score -> hubness -> summary."""

from __future__ import annotations

import argparse
import logging
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils.io import ensure_dir, load_json, load_yaml, save_json

logger = logging.getLogger(__name__)


def run(cmd: list[str]) -> None:
    logger.info("RUN: %s", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def write_summary(cfg: dict) -> Path:
    out_dir = ensure_dir(Path(cfg["output_dir"]))
    summary: dict = {
        "stage": cfg["stage"],
        "dataset": cfg["dataset"]["name"],
        "seeds": cfg["train"]["seeds"],
        "train": [],
        "scoring": [],
        "hubness": [],
        "paper_unspecified_choices": cfg.get("paper_unspecified_choices", {}),
    }

    train_all = Path(cfg["output_dir"]) / "train" / "all_seeds.json"
    if train_all.exists():
        summary["train"] = load_json(train_all)

    score_all = Path(cfg["output_dir"]) / "scoring" / "all_seeds.json"
    if score_all.exists():
        summary["scoring"] = load_json(score_all)

    hub_all = Path(cfg["output_dir"]) / "hubness" / "all_seeds.json"
    if hub_all.exists():
        summary["hubness"] = load_json(hub_all)

    meta_path = Path(cfg["dataset"]["processed_dir"]) / f"meta_stage{cfg['stage']}.json"
    if meta_path.exists():
        summary["data_meta"] = load_json(meta_path)
        targets = cfg["dataset"].get("paper_pair_targets")
        if targets and summary["data_meta"].get("counts"):
            counts = summary["data_meta"]["counts"]
            mismatch = {}
            for split, target in targets.items():
                if split == "total":
                    got = sum(int(counts[s]["pairs"]) for s in ("train", "dev", "test") if s in counts)
                else:
                    got = int(counts.get(split, {}).get("pairs", -1))
                if got != int(target):
                    mismatch[split] = {"paper": int(target), "got": got}
            summary["pair_count_vs_paper"] = {
                "targets": targets,
                "mismatch": mismatch,
                "ok": len(mismatch) == 0,
            }

    stage = int(cfg["stage"])
    lines = [
        f"# Stage {stage} summary ({cfg['dataset']['name']})",
        "",
    ]
    if stage < 2:
        lines.extend(
            [
                "> **Pilot:** Smaller WD-H subset with the **same CLIP-FT recipe** as Stage~2. "
                "Stage~2 remains the confirmatory full-data run.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "> **Confirmatory:** Full WD-H (Table 1 counts). Primary CSLS metric is "
                "**mean F1 gain** over bank×k searches; “best CSLS” is chosen by "
                "**validation F1** only.",
                "",
            ]
        )

    lines.extend(
        [
            "| Seed | Cosine F1 | Mean ΔF1 (CSLS−cos) | ΔF1 std | Best CSLS F1 | Hub FP cos | Hub FP CSLS |",
            "|------|-----------|---------------------|---------|--------------|------------|-------------|",
        ]
    )
    scoring_rows = summary.get("scoring") or []
    hub_rows = summary.get("hubness") or []
    hub_by_seed = {h.get("seed"): h for h in hub_rows}
    detail_lines: list[str] = ["", "## Per-seed detail", ""]
    mean_gains: list[float] = []
    cos_f1s: list[float] = []
    for row in scoring_rows:
        seed = row.get("seed")
        agg = row.get("aggregates") or {}
        best = agg.get("best_csls") or {}
        test = best.get("test") or {}
        cos = row.get("cosine") or {}
        cos_test = cos.get("test") or {}
        hub = hub_by_seed.get(seed, {}).get("hub_fp", {})
        mean_gain = float(agg.get("f1_gain_mean") or 0)
        cos_f1 = float(agg.get("cosine_test_f1") or 0)
        mean_gains.append(mean_gain)
        cos_f1s.append(cos_f1)
        lines.append(
            "| {seed} | {cos:.4f} | {gain:.4f} | {std:.4f} | {csls:.4f} | {hcos} | {hcsls} |".format(
                seed=seed,
                cos=cos_f1,
                gain=mean_gain,
                std=float(agg.get("f1_gain_std") or 0),
                csls=float(test.get("f1") or 0),
                hcos=hub.get("cosine_hub_fp", "-"),
                hcsls=hub.get("csls_hub_fp", "-"),
            )
        )
        boot = best.get("bootstrap") or {}
        map_cov = (hub.get("bank_entity_id_mapping") or {}) if isinstance(hub, dict) else {}
        detail_lines.extend(
            [
                f"### Seed {seed}",
                f"- Cosine: P={cos_test.get('precision')} R={cos_test.get('recall')} "
                f"F1={cos_test.get('f1')} theta={cos.get('theta')} "
                f"ms/1k={cos.get('ms_per_1k')}",
                f"- **Mean CSLS−cosine ΔF1** over bank runs: {mean_gain:.4f} "
                f"(std {float(agg.get('f1_gain_std') or 0):.4f}, n={agg.get('n_runs')})",
                f"- Best CSLS (val-selected): P={test.get('precision')} R={test.get('recall')} "
                f"F1={test.get('f1')} k={best.get('k')} theta={best.get('theta')} "
                f"bank={best.get('bank_size')} score_space={best.get('score_space')} "
                f"dev_f1={best.get('dev_f1')} ms/1k={best.get('ms_per_1k')}",
                f"- Best-run ΔF1: {best.get('f1_gain')} "
                f"bootstrap CI=[{boot.get('ci_low')}, {boot.get('ci_high')}]",
                f"- Hub FP (NN-to-hub): cosine={hub.get('cosine_hub_fp')} "
                f"CSLS={hub.get('csls_hub_fp')} "
                f"share cos={hub.get('cosine_hub_fp_share')} "
                f"csls={hub.get('csls_hub_fp_share')}",
                f"- Bank entity-id map coverage (expect ~0 under entity splits): {map_cov}",
                "",
            ]
        )

    if mean_gains:
        summary["across_seeds"] = {
            "n_seeds": len(mean_gains),
            "cosine_f1_mean": float(statistics.mean(cos_f1s)),
            "cosine_f1_std": float(statistics.stdev(cos_f1s)) if len(cos_f1s) > 1 else 0.0,
            "mean_delta_f1_mean": float(statistics.mean(mean_gains)),
            "mean_delta_f1_std": float(statistics.stdev(mean_gains)) if len(mean_gains) > 1 else 0.0,
        }
        lines.extend(
            [
                "",
                "## Across seeds (primary)",
                "",
                f"- n_seeds: {summary['across_seeds']['n_seeds']}",
                f"- Cosine F1: {summary['across_seeds']['cosine_f1_mean']:.4f} "
                f"± {summary['across_seeds']['cosine_f1_std']:.4f}",
                f"- Mean CSLS−cosine ΔF1: {summary['across_seeds']['mean_delta_f1_mean']:.4f} "
                f"± {summary['across_seeds']['mean_delta_f1_std']:.4f}",
            ]
        )

    lines.extend(detail_lines)
    lines.append("## Paper-unspecified choices")
    lines.append("")
    for k, v in (summary.get("paper_unspecified_choices") or {}).items():
        lines.append(f"- **{k}**: {v}")
    if summary.get("pair_count_vs_paper"):
        lines.extend(
            [
                "",
                "## Pair counts vs paper Table 1",
                "",
                f"- ok: {summary['pair_count_vs_paper']['ok']}",
                f"- mismatch: {summary['pair_count_vs_paper']['mismatch']}",
            ]
        )
    # Batching from first train seed if present
    train_rows = summary.get("train") or []
    if train_rows:
        batching = train_rows[0].get("batching")
        if batching:
            lines.extend(["", "## Batching", "", f"```json\n{batching}\n```"])

    md_path = out_dir / "summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    json_path = out_dir / "summary.json"
    save_json(summary, json_path)
    logger.info("Wrote %s and %s", json_path, md_path)
    return json_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=[0, 1, 2], required=True)
    parser.add_argument("--skip-data", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument("--skip-score", action="store_true")
    parser.add_argument("--skip-hubness", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    config = ROOT / "configs" / f"stage{args.stage}.yaml"
    cfg = load_yaml(config)
    py = sys.executable

    if not args.skip_data:
        run([py, "scripts/build_wdh_pairs.py", "--config", str(config)])

    if not args.skip_train:
        train_cmd = [py, "scripts/train_clip_ft.py", "--config", str(config)]
        if args.seed is not None:
            train_cmd.extend(["--seed", str(args.seed)])
        run(train_cmd)

    if not args.skip_cache:
        cache_cmd = [py, "scripts/cache_embeddings.py", "--config", str(config)]
        if args.seed is not None:
            cache_cmd.extend(["--seed", str(args.seed)])
        run(cache_cmd)

    if not args.skip_score:
        score_cmd = [py, "scripts/evaluate_scoring.py", "--config", str(config)]
        if args.seed is not None:
            score_cmd.extend(["--seed", str(args.seed)])
        run(score_cmd)

    if not args.skip_hubness:
        hub_cmd = [py, "scripts/analyze_hubness.py", "--config", str(config)]
        if args.seed is not None:
            hub_cmd.extend(["--seed", str(args.seed)])
        run(hub_cmd)

    write_summary(cfg)


if __name__ == "__main__":
    main()
