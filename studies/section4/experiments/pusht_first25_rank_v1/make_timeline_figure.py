"""Plot free versus same-time true A/B score advantages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--title", required=True)
    args = parser.parse_args()
    payload = json.loads(args.timeline.read_text(encoding="utf-8"))
    steps = [
        5 * int(key[1:]) for key in ("k1", "k2", "k3", "k4", "k5")
    ]
    free = [
        payload["timeline"][f"k{k}"]["free_b_minus_a_advantage"]
        for k in range(1, 6)
    ]
    true = [
        payload["timeline"][f"k{k}"]["true_b_minus_a_advantage"]
        for k in range(1, 6)
    ]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(steps, free, marker="o", label="FREE predicted")
    axis.plot(steps, true, marker="s", label="TRUE observation")
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xlabel("physical environment step")
    axis.set_ylabel("score advantage: score(A) - score(B)")
    axis.set_title(args.title)
    axis.grid(alpha=0.25)
    axis.legend()
    annotation = (
        f"A first success: {payload['A']['success_step']}  "
        f"B first success: {payload['B']['success_step']}  "
        f"physical winner: {payload['better']}\n"
        f"FREE={payload['FREE']}  RESET4={payload['RESET4']}  "
        f"TRUE-END={payload['TRUE_END']}  "
        f"candidate A/B={payload['A_candidate_index']}/"
        f"{payload['B_candidate_index']}"
    )
    axis.text(
        0.01,
        -0.25,
        annotation,
        transform=axis.transAxes,
        fontsize=8,
        va="top",
    )
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)
    plt.close(figure)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
