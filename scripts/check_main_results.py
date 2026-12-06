"""Recompute the README's three headline comparisons from saved window counts."""

import csv
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results"


def window_mean(path, numerator, denominator=None):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    count = len(rows) if denominator is None else sum(int(row[denominator]) for row in rows)
    return sum(int(row[numerator]) for row in rows) / count


def main():
    representation = RESULTS / "tracking_improvement/evaluation/final"
    absolute, relative = (
        mean(window_mean(representation / f"{method}_seed{seed}_windows.csv", "distance_sum", "steps")
             for seed in (10, 11, 12))
        for method in ("absolute_base", "relative_base")
    )
    print(f"Representation Final mean distance: {absolute:.3f} -> {relative:.3f} cells")

    boundary = RESULTS / "tracking_boundary_stability/evaluation/final"
    r_decay, b_decay = (
        mean(window_mean(boundary / f"{condition}_seed{seed}_guard_windows.csv", "close_ticks", "ticks")
             for seed in range(60, 65))
        for condition in ("R-Decay", "B-Decay")
    )
    print(f"Boundary Final close: {r_decay:.3%} -> {b_decay:.3%}")

    action = RESULTS / "tracking_action_resolution/evaluation"
    for split in ("final", "stress"):
        paths_a10, paths_a14 = (
            [action / split / f"Hybrid-H3-A{actions}_s{seed}_windows.csv" for seed in range(60, 65)]
            for actions in (10, 14)
        )
        close_a10, close_a14 = (
            mean(window_mean(path, "close_ticks", "ticks") for path in paths)
            for paths in (paths_a10, paths_a14)
        )
        if split == "final":
            hits_a10, hits_a14 = (
                mean(window_mean(path, "hits") for path in paths)
                for paths in (paths_a10, paths_a14)
            )
            print(f"Hybrid Final hits per 300 ticks: {hits_a10:.4f} -> {hits_a14:.4f}"
                  f" ({hits_a14 - hits_a10:+.4f})")
            print(f"Hybrid Final close: {close_a10:.4%} -> {close_a14:.4%}"
                  f" ({100 * (close_a14 - close_a10):+.4f} percentage points)")
        else:
            print(f"Hybrid Stress close: {close_a10:.4%} -> {close_a14:.4%}")


if __name__ == "__main__":
    main()
