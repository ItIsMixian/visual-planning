"""Audit and summarize the PushT first-25-step ranking attribution."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


THIS = Path(__file__).resolve()
ROOT = THIS.parents[2]
sys.path.insert(0, str(ROOT / ".agent_safety"))

from path_guard import assert_safe_path  # noqa: E402


MODELS = ("native_lewm", "dino_wm", "jepa_wm")
MODEL_PREFIX = {
    "native_lewm": "native",
    "dino_wm": "dino",
    "jepa_wm": "jepa",
}
OUTCOMES = ("both_success", "fix", "break", "both_fail")
PREFERENCE_TOLERANCE = 1e-10
ACTION_TOLERANCE = 1e-6


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty table: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pref(scores: list[float], tolerance: float = PREFERENCE_TOLERANCE) -> str:
    if abs(float(scores[0]) - float(scores[1])) <= tolerance:
        return "tie"
    return "A" if scores[0] < scores[1] else "B"


def correct(preference: str, truth: str) -> bool | None:
    if preference == "tie" or truth == "tie":
        return None
    return preference == truth


def exact_mcnemar_p(fix: int, broke: int) -> float:
    discordant = fix + broke
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index)
        for index in range(min(fix, broke) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    output = {}
    ordered = sorted(pvalues.items(), key=lambda item: item[1])
    running = 0.0
    count = len(ordered)
    for rank, (name, value) in enumerate(ordered):
        adjusted = min(1.0, (count - rank) * value)
        running = max(running, adjusted)
        output[name] = running
    return output


def bootstrap_difference(
    a: np.ndarray,
    b: np.ndarray,
    *,
    draws: int,
    seed: int,
) -> tuple[float, float, float]:
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(delta), size=(draws, len(delta)))
    samples = delta[indices].mean(axis=1)
    return (
        float(delta.mean()),
        float(np.quantile(samples, 0.025)),
        float(np.quantile(samples, 0.975)),
    )


def action_sha256(action: np.ndarray) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(action, dtype=np.float32).tobytes()
    ).hexdigest()


def load_timeline(
    timeline_root: Path,
    model_prefix: str,
    pair_index: int,
    version: str,
) -> dict[str, Any]:
    return read_json(
        timeline_root
        / f"timeline_{model_prefix}_{version}"
        / f"pair_{pair_index:03d}.json"
    )


def combine_parts(
    parts: list[Path],
    indices: range,
    suffix: str,
) -> dict[int, Path]:
    output = {}
    for part in parts:
        for scene_index in indices:
            path = part / f"scene_{scene_index:03d}{suffix}"
            if path.exists():
                if scene_index in output:
                    raise AssertionError(
                        f"duplicate scene {scene_index}: {output[scene_index]} and {path}"
                    )
                output[scene_index] = path
    return output


def confirmation_summary(
    args: argparse.Namespace,
    output: Path,
) -> dict[str, Any]:
    score_parts = {
        "native_lewm": [
            args.top1_root / "confirmation_scoring_native_v1"
        ],
        "dino_wm": [
            args.top1_root / "confirmation_scoring_dino_v1",
            args.run_root / "confirmation_scoring_dino_tail20_v1",
        ],
        "jepa_wm": [
            args.top1_root / "confirmation_scoring_jepa_v1",
            args.run_root / "confirmation_scoring_jepa_tail20_v1",
        ],
    }
    execution_parts = {
        "native_lewm": [
            args.top1_root / "confirmation_execution_native_v1"
        ],
        "dino_wm": [
            args.top1_root / "confirmation_execution_dino_v1",
            args.run_root / "confirmation_execution_dino_tail20_v1",
        ],
        "jepa_wm": [
            args.top1_root / "confirmation_execution_jepa_v1",
            args.run_root / "confirmation_execution_jepa_tail20_v1",
        ],
    }
    source_parts = {
        "native_lewm": [
            args.top1_root / "confirmation_source/native_lewm/none_v1"
        ],
        "dino_wm": [
            args.top1_root / "confirmation_source/dino_wm/none_v1"
        ],
        "jepa_wm": [
            args.top1_root / "confirmation_source/jepa_wm/none_v1",
            args.run_root
            / "confirmation_source_ext/jepa_wm/none_20_40_v1",
        ],
    }
    expected = range(40)
    result: dict[str, Any] = {
        "classification": "POST_HOC_MECHANISM_CHECK_ON_PREVIOUSLY_FROZEN_CONFIRMATION",
        "blind_confirmation": False,
        "note": (
            "The 40 starts were frozen before top1/mean labels were inspected, "
            "but their aggregate outcomes had already been inspected before this "
            "ranking-attribution analysis."
        ),
        "models": {},
    }
    per_scene_rows = []
    pvalues = {}
    first25_pvalues = {}
    for model in MODELS:
        score_files = combine_parts(
            score_parts[model], expected, ".json"
        )
        execution_files = combine_parts(
            execution_parts[model], expected, ".json"
        )
        source_files = combine_parts(
            source_parts[model], expected, ".json"
        )
        if len(score_files) != 40 or len(execution_files) != 40:
            result["models"][model] = {
                "status": "partial",
                "scored": len(score_files),
                "executed": len(execution_files),
                "original_sources": len(source_files),
            }
            continue
        groups = {
            name: np.zeros(40, dtype=np.int8)
            for name in ("N1", "NM", "F1", "FM")
        }
        first_segment = {
            name: np.zeros(40, dtype=np.int8)
            for name in ("N1", "NM", "F1", "FM")
        }
        nm_original_mismatches = []
        nm_first25_mismatches = []
        for scene_index in range(40):
            score = read_json(score_files[scene_index])
            execution = read_json(execution_files[scene_index])
            source = read_json(source_files[scene_index])
            if score["scene_index"] != scene_index:
                raise AssertionError("confirmation score scene index mismatch")
            if execution["scene_index"] != scene_index:
                raise AssertionError("confirmation execution scene index mismatch")
            expected_first25 = bool(
                source["success_step"] is not None
                and source["success_step"] <= 25
            )
            if bool(execution["groups"]["NM"]["full_success"]) != bool(
                source["success"]
            ):
                nm_original_mismatches.append(scene_index)
            if bool(
                execution["groups"]["NM"]["first_segment_success"]
            ) != expected_first25:
                nm_first25_mismatches.append(scene_index)
            row = {
                "model": model,
                "scene_index": scene_index,
                "scene_id": execution["scene_id"],
            }
            for group in groups:
                groups[group][scene_index] = int(
                    execution["groups"][group]["full_success"]
                )
                first_segment[group][scene_index] = int(
                    execution["groups"][group]["first_segment_success"]
                )
                row[f"{group}_success"] = groups[group][scene_index]
                row[f"{group}_first25"] = first_segment[group][scene_index]
            per_scene_rows.append(row)
        n1 = groups["N1"]
        f1 = groups["F1"]
        fix = int(np.sum((f1 == 1) & (n1 == 0)))
        broke = int(np.sum((f1 == 0) & (n1 == 1)))
        mean, lower, upper = bootstrap_difference(
            f1, n1, draws=20000, seed=20261208
        )
        pvalue = exact_mcnemar_p(fix, broke)
        n1_first = first_segment["N1"]
        f1_first = first_segment["F1"]
        first_fix = int(np.sum((f1_first == 1) & (n1_first == 0)))
        first_broke = int(np.sum((f1_first == 0) & (n1_first == 1)))
        first_mean, first_lower, first_upper = bootstrap_difference(
            f1_first, n1_first, draws=20000, seed=20261209
        )
        first_pvalue = exact_mcnemar_p(first_fix, first_broke)
        pvalues[model] = pvalue
        first25_pvalues[model] = first_pvalue
        result["models"][model] = {
            "status": "completed",
            "scenes": 40,
            "success": {
                group: int(values.sum()) for group, values in groups.items()
            },
            "first25_success": {
                group: int(values.sum())
                for group, values in first_segment.items()
            },
            "integrity": {
                "NM_matches_original_full_success": (
                    40 - len(nm_original_mismatches)
                ),
                "NM_matches_original_first25_success": (
                    40 - len(nm_first25_mismatches)
                ),
                "mismatched_scenes": sorted(
                    set(nm_original_mismatches + nm_first25_mismatches)
                ),
            },
            "F1_minus_N1": {
                "estimate": mean,
                "ci95_low": lower,
                "ci95_high": upper,
                "fix": fix,
                "break": broke,
                "exact_mcnemar_p": pvalue,
            },
            "first25_F1_minus_N1": {
                "estimate": first_mean,
                "ci95_low": first_lower,
                "ci95_high": first_upper,
                "fix": first_fix,
                "break": first_broke,
                "exact_mcnemar_p": first_pvalue,
            },
        }
    if len(pvalues) == 3:
        adjusted = holm(pvalues)
        first25_adjusted = holm(first25_pvalues)
        for model, value in adjusted.items():
            result["models"][model]["F1_minus_N1"][
                "holm_adjusted_p"
            ] = value
            result["models"][model]["first25_F1_minus_N1"][
                "holm_adjusted_p"
            ] = first25_adjusted[model]
    if per_scene_rows:
        write_csv(output / "confirmation_per_scene.csv", per_scene_rows)
    write_json(output / "confirmation_summary.json", result)
    return result


def confirmation_timeline_analysis(
    args: argparse.Namespace,
    output: Path,
) -> dict[str, Any]:
    pair_version = "v2" if args.shadow_continuation else "v1"
    timeline_version = "v2" if args.shadow_continuation else "v1"
    pair_root = (
        args.run_root / f"confirmation_native_n1_f1_pairs_{pair_version}"
    )
    if not (pair_root / "pairs.json").exists():
        return {"status": "not_run", "reason": "confirmation pair root missing"}
    pairs = read_json(pair_root / "pairs.json")["records"]
    timeline_dirs = {
        model: args.run_root
        / f"confirmation_timeline_{MODEL_PREFIX[model]}_{timeline_version}"
        for model in MODELS
    }
    per_model_rows = []
    per_k_rows = []
    result: dict[str, Any] = {
        "classification": "POST_HOC_CONFIRMATION_TIMELINE_CHECK",
        "shadow_continuation_after_success": args.shadow_continuation,
        "models": {},
    }
    for model in MODELS:
        timeline_dir = timeline_dirs[model]
        files = sorted(timeline_dir.glob("pair_*.json"))
        if len(files) != 40:
            result["models"][model] = {
                "status": "partial",
                "completed": len(files),
            }
            continue
        model_rows = []
        model_k_rows = []
        for pair_index, pair in enumerate(pairs):
            timeline = read_json(
                timeline_dir / f"pair_{pair_index:03d}.json"
            )
            free_correct = correct(timeline["FREE"], pair["better"])
            reset_correct = correct(timeline["RESET4"], pair["better"])
            true_correct = correct(timeline["TRUE_END"], pair["better"])
            model_rows.append(
                {
                    "scene_index": pair_index,
                    "scene_id": pair["scene_id"],
                    "model": model,
                    "first25_outcome": pair["outcome"],
                    "physical_truth": pair["better"],
                    "A_success": pair["A"]["success"],
                    "B_success": pair["B"]["success"],
                    "A_success_step": pair["A"]["success_step"],
                    "B_success_step": pair["B"]["success_step"],
                    "A_position_error_at_stop": pair["A"][
                        "position_error"
                    ],
                    "B_position_error_at_stop": pair["B"][
                        "position_error"
                    ],
                    "A_position_error_at_25": pair["A"][
                        "position_error_at_25"
                    ],
                    "B_position_error_at_25": pair["B"][
                        "position_error_at_25"
                    ],
                    "FREE": timeline["FREE"],
                    "RESET4": timeline["RESET4"],
                    "TRUE_END": timeline["TRUE_END"],
                    "FREE_correct": free_correct,
                    "RESET4_correct": reset_correct,
                    "TRUE_END_correct": true_correct,
                    "RESET4_fixed": bool(
                        free_correct is False and reset_correct is True
                    ),
                    "RESET4_broke": bool(
                        free_correct is True and reset_correct is False
                    ),
                    "FREE_scores_A_B": json.dumps(
                        timeline["free_final_scores"]
                    ),
                    "RESET4_scores_A_B": json.dumps(
                        timeline["reset4_scores"]
                    ),
                    "TRUE_END_scores_A_B": json.dumps(
                        timeline["true_end_scores"]
                    ),
                }
            )
            for k in range(1, 6):
                item = timeline["timeline"][f"k{k}"]
                step = int(item["physical_step"])
                both_active = all(
                    pair[arm]["success_step"] is None
                    or pair[arm]["success_step"] >= step
                    for arm in ("A", "B")
                )
                scoring_observation_available = (
                    both_active or args.shadow_continuation
                )
                disagreement = (
                    scoring_observation_available
                    and item["free_preference"] != "tie"
                    and item["true_preference"] != "tie"
                    and item["free_preference"] != item["true_preference"]
                )
                model_k_rows.append(
                    {
                        "scene_index": pair_index,
                        "scene_id": pair["scene_id"],
                        "model": model,
                        "first25_outcome": pair["outcome"],
                        "k": k,
                        "physical_step": step,
                        "both_branches_active_at_step": both_active,
                        "shadow_scoring_observation_available": (
                            scoring_observation_available
                        ),
                        "FREE_preference": item["free_preference"],
                        "TRUE_preference": item["true_preference"],
                        "preference_disagreement": disagreement,
                        "B_minus_A_FREE_advantage": item[
                            "free_b_minus_a_advantage"
                        ],
                        "B_minus_A_TRUE_advantage": item[
                            "true_b_minus_a_advantage"
                        ],
                        "relative_bias": item["relative_bias"],
                    }
                )
        per_model_rows.extend(model_rows)
        per_k_rows.extend(model_k_rows)
        by_outcome = {}
        for outcome in ("fix", "break", "both_success", "both_fail"):
            rows = [
                row
                for row in model_rows
                if row["first25_outcome"] == outcome
            ]
            k_summary = {}
            for k in range(1, 6):
                valid = [
                    row
                    for row in model_k_rows
                    if row["first25_outcome"] == outcome
                    and row["k"] == k
                    and row["shadow_scoring_observation_available"]
                ]
                k_summary[f"k{k}"] = {
                    "valid_pairs": len(valid),
                    "preference_disagreement": sum(
                        row["preference_disagreement"] for row in valid
                    ),
                }
            by_outcome[outcome] = {
                "pairs": len(rows),
                "FREE_correct": sum(
                    row["FREE_correct"] is True for row in rows
                ),
                "RESET4_correct": sum(
                    row["RESET4_correct"] is True for row in rows
                ),
                "TRUE_END_correct": sum(
                    row["TRUE_END_correct"] is True for row in rows
                ),
                "RESET4_fixed": sum(
                    row["RESET4_fixed"] for row in rows
                ),
                "RESET4_broke": sum(
                    row["RESET4_broke"] for row in rows
                ),
                "timeline": k_summary,
            }
        result["models"][model] = {
            "status": "completed",
            "scenes": 40,
            "first25_outcomes": {
                outcome: sum(
                    pair["outcome"] == outcome for pair in pairs
                )
                for outcome in OUTCOMES
            },
            "first25_successes": {
                "A": sum(pair["A"]["success"] for pair in pairs),
                "B": sum(pair["B"]["success"] for pair in pairs),
            },
            "by_first25_outcome": by_outcome,
        }
    if per_model_rows:
        write_csv(
            output / "confirmation_per_scene_model.csv",
            per_model_rows,
        )
    if per_k_rows:
        write_csv(output / "confirmation_per_scene_k.csv", per_k_rows)
    write_json(output / "confirmation_timeline_summary.json", result)
    return result


def make_core_figure(
    args: argparse.Namespace,
    output: Path,
) -> Path:
    import matplotlib.pyplot as plt

    timeline_root = args.run_root
    pair = read_json(args.pair_root / "pairs.json")["records"][0]
    support_index = next(
        record["pair_index"]
        for record in read_json(args.pair_root / "pairs.json")["records"]
        if record["outcome"] == "fix"
    )
    break_index = next(
        record["pair_index"]
        for record in read_json(args.pair_root / "pairs.json")["records"]
        if record["outcome"] == "break"
    )
    selected = [
        (
            support_index,
            "Support: Native first-segment Fix",
        ),
        (
            break_index,
            "Counterexample: Native first-segment Break",
        ),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for axis, (pair_index, title) in zip(axes, selected):
        payload = load_timeline(
            timeline_root,
            "native",
            pair_index,
            "v2" if args.shadow_continuation else "v1",
        )
        steps = [5 * k for k in range(1, 6)]
        free = [
            payload["timeline"][f"k{k}"]["free_b_minus_a_advantage"]
            for k in range(1, 6)
        ]
        true = [
            payload["timeline"][f"k{k}"]["true_b_minus_a_advantage"]
            for k in range(1, 6)
        ]
        endpoint = min(
            value
            for value in (
                payload["A"]["success_step"],
                payload["B"]["success_step"],
                25,
            )
            if value is not None
        )
        valid = [step <= endpoint for step in steps]
        axis.plot(
            np.asarray(steps)[valid],
            np.asarray(free)[valid],
            marker="o",
            label="FREE predicted",
        )
        axis.plot(
            np.asarray(steps)[valid],
            np.asarray(true)[valid],
            marker="s",
            label="same-time TRUE observation",
        )
        if not all(valid):
            axis.scatter(
                np.asarray(steps)[np.logical_not(valid)],
                np.asarray(free)[np.logical_not(valid)],
                facecolors="none",
                edgecolors="C0",
            )
            axis.scatter(
                np.asarray(steps)[np.logical_not(valid)],
                np.asarray(true)[np.logical_not(valid)],
                facecolors="none",
                edgecolors="C1",
            )
        axis.axhline(0, color="black", linewidth=1)
        axis.set_title(title)
        axis.set_xlabel("physical environment step")
        axis.set_ylabel("score(A) - score(B); positive favors B")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        axis.text(
            0.01,
            0.02,
            (
                f"scene {pair_index}; A/B success step="
                f"{payload['A']['success_step']}/"
                f"{payload['B']['success_step']}\n"
                f"FREE={payload['FREE']}  RESET4={payload['RESET4']}  "
                f"TRUE-END={payload['TRUE_END']}"
            ),
            transform=axis.transAxes,
            fontsize=8,
            va="bottom",
        )
    figure.tight_layout()
    figure_path = assert_safe_path(
        output / "native_first25_predicted_vs_true_ab_advantage.png",
        "write",
    )
    figure.savefig(figure_path, dpi=180)
    plt.close(figure)
    return figure_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--pair-root", type=Path, required=True)
    parser.add_argument("--timeline-root", type=Path, required=True)
    parser.add_argument("--top1-root", type=Path, required=True)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--confirmation-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shadow-continuation", action="store_true")
    args = parser.parse_args()
    output = assert_safe_path(args.output, "write")
    output.mkdir(parents=True, exist_ok=False)

    pairs_payload = read_json(args.pair_root / "pairs.json")
    pairs = pairs_payload["records"]
    actions = np.load(args.pair_root / "action_pairs.npz")["actions"]
    scenes = read_json(args.scene_manifest)["scenes"]
    integrity = {
        "pair_count": len(pairs),
        "action_pair_shape": list(actions.shape),
        "action_candidate_replay_max_abs_error": 0.0,
        "action_sha256_mismatches": [],
        "execution_first25_success_mismatches": [],
        "A_B_initial_observation_max_abs_error": 0.0,
        "manifest_initial_to_reset_observation_max_abs_error": 0.0,
        "candidate_id_mismatches": [],
        "native_selection_replay": {
            "old_FREE_A_or_tie": 0,
            "old_RESET4_B_or_tie": 0,
        },
        "sham_acceptance": {},
    }
    per_scene_rows = []
    per_model_rows = []
    per_k_rows = []
    full_crosswalk = Counter()
    success_step_25_fix_b = 0
    success_step_25_break_a = 0
    winner_position_closer = Counter()
    winner_angle_closer = Counter()
    timeline_payloads = {
        model: [
            load_timeline(
                args.timeline_root,
                MODEL_PREFIX[model],
                pair_index,
                "v2" if args.shadow_continuation else "v1",
            )
            for pair_index in range(len(pairs))
        ]
        for model in MODELS
    }
    for pair_index, pair in enumerate(pairs):
        scene_index = int(pair["scene_index"])
        score = read_json(
            args.top1_root
            / "scoring_native_full_v1"
            / f"scene_{scene_index:03d}.json"
        )
        execution = read_json(
            args.top1_root
            / "execution_native_full_v1"
            / f"scene_{scene_index:03d}.json"
        )
        score_actions = np.asarray(
            [
                score["none_top1"]["physical"],
                score["first_top1"]["physical"],
            ],
            dtype=np.float32,
        )
        action_error = float(
            np.max(np.abs(score_actions - actions[pair_index]))
        )
        integrity["action_candidate_replay_max_abs_error"] = max(
            integrity["action_candidate_replay_max_abs_error"],
            action_error,
        )
        if action_error > ACTION_TOLERANCE:
            raise AssertionError(
                f"scene {scene_index}: action replay differs by {action_error}"
            )
        candidate_ids = (
            int(score["none_top1"]["candidate_index"]),
            int(score["first_top1"]["candidate_index"]),
        )
        if candidate_ids != (
            int(pair["A_candidate_index"]),
            int(pair["B_candidate_index"]),
        ):
            integrity["candidate_id_mismatches"].append(scene_index)
        digests = (
            action_sha256(actions[pair_index, 0]),
            action_sha256(actions[pair_index, 1]),
        )
        if digests != (
            pair["A_action_sha256"],
            pair["B_action_sha256"],
        ):
            integrity["action_sha256_mismatches"].append(scene_index)
        execution_truth = (
            bool(execution["groups"]["N1"]["first_segment_success"]),
            bool(execution["groups"]["F1"]["first_segment_success"]),
        )
        pair_truth = (bool(pair["A"]["success"]), bool(pair["B"]["success"]))
        if execution_truth != pair_truth:
            integrity["execution_first25_success_mismatches"].append(
                scene_index
            )
        with np.load(
            args.pair_root / f"pair_{pair_index:03d}.npz"
        ) as trajectory:
            initial = np.asarray(scenes[scene_index]["initial_state"])
            state_a0 = np.asarray(trajectory["A_states"])[0]
            state_b0 = np.asarray(trajectory["B_states"])[0]
            integrity["A_B_initial_observation_max_abs_error"] = max(
                integrity["A_B_initial_observation_max_abs_error"],
                float(np.max(np.abs(state_a0 - state_b0))),
            )
            # The environment's reset observation includes its first physics
            # update from the requested state. Both arms must share that
            # resulting observation; it need not equal the manifest state.
            integrity[
                "manifest_initial_to_reset_observation_max_abs_error"
            ] = max(
                integrity[
                    "manifest_initial_to_reset_observation_max_abs_error"
                ],
                float(np.max(np.abs(state_a0 - initial))),
            )
        full_a = bool(execution["groups"]["N1"]["full_success"])
        full_b = bool(execution["groups"]["F1"]["full_success"])
        full_outcome = (
            "both_success"
            if full_a and full_b
            else "fix"
            if full_b
            else "break"
            if full_a
            else "both_fail"
        )
        full_crosswalk[(pair["outcome"], full_outcome)] += 1
        if pair["outcome"] == "fix" and pair["B"]["success_step"] == 25:
            success_step_25_fix_b += 1
        if pair["outcome"] == "break" and pair["A"]["success_step"] == 25:
            success_step_25_break_a += 1
        winner = "B" if pair["outcome"] == "fix" else "A"
        loser = "A" if winner == "B" else "B"
        if pair["outcome"] in ("fix", "break"):
            winner_position_closer[pair["outcome"]] += int(
                pair[winner]["position_error"]
                < pair[loser]["position_error"]
            )
            winner_angle_closer[pair["outcome"]] += int(
                pair[winner]["angle_error"] < pair[loser]["angle_error"]
            )
        if pair["old_FREE_preference"] in ("A", "tie"):
            integrity["native_selection_replay"]["old_FREE_A_or_tie"] += 1
        if pair["old_RESET4_preference"] in ("B", "tie"):
            integrity["native_selection_replay"]["old_RESET4_B_or_tie"] += 1
        per_scene_rows.append(
            {
                "scene_index": scene_index,
                "scene_id": pair["scene_id"],
                "native_first25_outcome": pair["outcome"],
                "first25_truth": pair["better"],
                "A_candidate_index": pair["A_candidate_index"],
                "B_candidate_index": pair["B_candidate_index"],
                "selected_same_candidate": pair["selected_same_candidate"],
                "different_candidate_same_prefix": pair[
                    "different_candidate_same_prefix"
                ],
                "different_prefix_same_outcome": pair[
                    "different_prefix_same_outcome"
                ],
                "A_success": pair["A"]["success"],
                "B_success": pair["B"]["success"],
                "A_success_step": pair["A"]["success_step"],
                "B_success_step": pair["B"]["success_step"],
                "A_position_error_at_stop_or_25": pair["A"][
                    "position_error"
                ],
                "B_position_error_at_stop_or_25": pair["B"][
                    "position_error"
                ],
                "A_position_error_at_25": pair["A"][
                    "position_error_at_25"
                ],
                "B_position_error_at_25": pair["B"][
                    "position_error_at_25"
                ],
                "A_angle_error_at_stop_or_25": pair["A"]["angle_error"],
                "B_angle_error_at_stop_or_25": pair["B"]["angle_error"],
                "A_angle_error_at_25": pair["A"]["angle_error_at_25"],
                "B_angle_error_at_25": pair["B"]["angle_error_at_25"],
                "A_first_contact_step": pair["A"]["first_contact_step"],
                "B_first_contact_step": pair["B"]["first_contact_step"],
                "A_first_contact_side": pair["A"]["first_contact_side"],
                "B_first_contact_side": pair["B"]["first_contact_side"],
                "A_contact_duration_steps": pair["A"][
                    "contact_duration_steps"
                ],
                "B_contact_duration_steps": pair["B"][
                    "contact_duration_steps"
                ],
                "native_full_outcome": full_outcome,
                "N1_full_success": full_a,
                "F1_full_success": full_b,
            }
        )
        for model in MODELS:
            timeline = timeline_payloads[model][pair_index]
            free_correct = correct(timeline["FREE"], pair["better"])
            reset_correct = correct(timeline["RESET4"], pair["better"])
            true_correct = correct(timeline["TRUE_END"], pair["better"])
            free_scores = timeline["free_final_scores"]
            reset_scores = timeline["reset4_scores"]
            true_scores = timeline["true_end_scores"]
            valid_ks = []
            for k in range(1, 6):
                physical_step = 5 * k
                active = all(
                    pair[arm]["success_step"] is None
                    or pair[arm]["success_step"] >= physical_step
                    for arm in ("A", "B")
                )
                if active or args.shadow_continuation:
                    valid_ks.append(k)
            disagreements = [
                k
                for k in valid_ks
                if timeline["timeline"][f"k{k}"]["free_preference"]
                not in ("tie",)
                and timeline["timeline"][f"k{k}"]["true_preference"]
                not in ("tie",)
                and timeline["timeline"][f"k{k}"]["free_preference"]
                != timeline["timeline"][f"k{k}"]["true_preference"]
            ]
            persistent_start = None
            for position, k in enumerate(valid_ks):
                if all(
                    timeline["timeline"][f"k{later}"][
                        "free_preference"
                    ]
                    not in ("tie",)
                    and timeline["timeline"][f"k{later}"][
                        "true_preference"
                    ]
                    not in ("tie",)
                    and timeline["timeline"][f"k{later}"][
                        "free_preference"
                    ]
                    != timeline["timeline"][f"k{later}"][
                        "true_preference"
                    ]
                    for later in valid_ks[position:]
                ):
                    persistent_start = k
                    break
            last_valid_k = valid_ks[-1] if valid_ks else None
            last_valid_free = (
                timeline["timeline"][f"k{last_valid_k}"][
                    "free_preference"
                ]
                if last_valid_k is not None
                else None
            )
            last_valid_true = (
                timeline["timeline"][f"k{last_valid_k}"][
                    "true_preference"
                ]
                if last_valid_k is not None
                else None
            )
            last_valid_free_correct = correct(
                last_valid_free, pair["better"]
            )
            last_valid_true_correct = correct(
                last_valid_true, pair["better"]
            )
            per_model_rows.append(
                {
                    "scene_index": scene_index,
                    "scene_id": pair["scene_id"],
                    "model": model,
                    "first25_outcome": pair["outcome"],
                    "physical_truth": pair["better"],
                    "A_success": pair["A"]["success"],
                    "B_success": pair["B"]["success"],
                    "A_success_step": pair["A"]["success_step"],
                    "B_success_step": pair["B"]["success_step"],
                    "FREE": timeline["FREE"],
                    "RESET4": timeline["RESET4"],
                    "TRUE_END": timeline["TRUE_END"],
                    "FREE_correct": free_correct,
                    "RESET4_correct": reset_correct,
                    "TRUE_END_correct": true_correct,
                    "RESET4_fixed": bool(
                        free_correct is False and reset_correct is True
                    ),
                    "RESET4_broke": bool(
                        free_correct is True and reset_correct is False
                    ),
                    "FREE_scores_A_B": json.dumps(free_scores),
                    "RESET4_scores_A_B": json.dumps(reset_scores),
                    "TRUE_END_scores_A_B": json.dumps(true_scores),
                    "B_minus_A_FREE_advantage": float(
                        free_scores[0] - free_scores[1]
                    ),
                    "B_minus_A_RESET4_advantage": float(
                        reset_scores[0] - reset_scores[1]
                    ),
                    "B_minus_A_TRUE_END_advantage": float(
                        true_scores[0] - true_scores[1]
                    ),
                    "TRUE_END_same_time_endpoint_observed": (
                        args.shadow_continuation
                        or (
                            (
                                pair["A"]["success_step"] is None
                                or pair["A"]["success_step"] >= 25
                            )
                            and (
                                pair["B"]["success_step"] is None
                                or pair["B"]["success_step"] >= 25
                            )
                        )
                    ),
                    "last_mutually_active_k": last_valid_k,
                    "earliest_valid_preference_disagreement_k": (
                        min(disagreements) if disagreements else None
                    ),
                    "persistent_preference_disagreement_start_k": (
                        persistent_start
                    ),
                    "last_valid_FREE_preference": last_valid_free,
                    "last_valid_TRUE_preference": last_valid_true,
                    "last_valid_FREE_correct": last_valid_free_correct,
                    "last_valid_TRUE_correct": last_valid_true_correct,
                }
            )
            for k in range(1, 6):
                timeline_k = timeline["timeline"][f"k{k}"]
                physical_step = int(timeline_k["physical_step"])
                both_active = all(
                    pair[arm]["success_step"] is None
                    or pair[arm]["success_step"] >= physical_step
                    for arm in ("A", "B")
                )
                scoring_observation_available = (
                    both_active or args.shadow_continuation
                )
                per_k_rows.append(
                    {
                        "scene_index": scene_index,
                        "scene_id": pair["scene_id"],
                        "model": model,
                        "first25_outcome": pair["outcome"],
                        "physical_truth": pair["better"],
                        "k": k,
                        "physical_step": physical_step,
                        "both_branches_active_at_step": both_active,
                        "shadow_scoring_observation_available": (
                            scoring_observation_available
                        ),
                        "free_scores_A_B": json.dumps(
                            timeline_k["free_scores"]
                        ),
                        "true_scores_A_B": json.dumps(
                            timeline_k["true_scores"]
                        ),
                        "B_minus_A_FREE_advantage": timeline_k[
                            "free_b_minus_a_advantage"
                        ],
                        "B_minus_A_TRUE_advantage": timeline_k[
                            "true_b_minus_a_advantage"
                        ],
                        "relative_bias_FREE_minus_TRUE": timeline_k[
                            "relative_bias"
                        ],
                        "A_cost_error_FREE_minus_TRUE": timeline_k[
                            "A_cost_error"
                        ],
                        "B_cost_error_FREE_minus_TRUE": timeline_k[
                            "B_cost_error"
                        ],
                        "FREE_preference": timeline_k["free_preference"],
                        "TRUE_preference": timeline_k["true_preference"],
                        "preference_disagreement": (
                            scoring_observation_available
                            and timeline_k["free_preference"] != "tie"
                            and timeline_k["true_preference"] != "tie"
                            and timeline_k["free_preference"]
                            != timeline_k["true_preference"]
                        ),
                    }
                )
    for model in MODELS:
        acceptance_dir = (
            args.top1_root / f"scoring_{MODEL_PREFIX[model]}_acceptance_v3"
        )
        acceptance_rows = []
        for path in sorted(acceptance_dir.glob("scene_*.json")):
            payload = read_json(path)
            acceptance_rows.append(
                {
                    "scene": path.stem,
                    **payload["score_diagnostics"],
                }
            )
        integrity["sham_acceptance"][model] = acceptance_rows
    integrity["passed"] = (
        not integrity["action_sha256_mismatches"]
        and not integrity["execution_first25_success_mismatches"]
        and not integrity["candidate_id_mismatches"]
        and integrity["action_candidate_replay_max_abs_error"]
        <= ACTION_TOLERANCE
        and integrity["A_B_initial_observation_max_abs_error"] <= 1e-9
    )
    write_csv(output / "per_scene.csv", per_scene_rows)
    write_csv(output / "per_scene_model.csv", per_model_rows)
    write_csv(output / "per_scene_k.csv", per_k_rows)

    model_summary = {}
    for model in MODELS:
        model_summary[model] = {}
        for outcome in ("fix", "break"):
            rows = [
                row
                for row in per_model_rows
                if row["model"] == model
                and row["first25_outcome"] == outcome
            ]
            free_wrong = [
                row for row in rows if row["FREE_correct"] is False
            ]
            final_k5_bias = Counter()
            last_valid_bias = Counter()
            for row in free_wrong:
                if row["last_mutually_active_k"] is not None:
                    last_valid = timeline_payloads[model][
                        row["scene_index"]
                    ]["timeline"][
                        f"k{row['last_mutually_active_k']}"
                    ]
                    a_error = float(last_valid["A_cost_error"])
                    b_error = float(last_valid["B_cost_error"])
                    if a_error < 0 and b_error > 0:
                        last_valid_bias[
                            "both_A_overestimated_and_B_underestimated"
                        ] += 1
                    elif a_error < 0:
                        last_valid_bias["A_overestimated"] += 1
                    elif b_error > 0:
                        last_valid_bias["B_underestimated"] += 1
                    else:
                        last_valid_bias["mixed_or_other"] += 1
                if not row["TRUE_END_same_time_endpoint_observed"]:
                    final_k5_bias["terminal_censored"] += 1
                    continue
                timeline = timeline_payloads[model][row["scene_index"]]
                final = timeline["timeline"]["k5"]
                a_error = float(final["A_cost_error"])
                b_error = float(final["B_cost_error"])
                if a_error < 0 and b_error > 0:
                    final_k5_bias[
                        "both_A_overestimated_and_B_underestimated"
                    ] += 1
                elif a_error < 0:
                    final_k5_bias["A_overestimated"] += 1
                elif b_error > 0:
                    final_k5_bias["B_underestimated"] += 1
                else:
                    final_k5_bias["mixed_or_other"] += 1
            model_summary[model][outcome] = {
                "pairs": len(rows),
                "FREE_correct": sum(
                    row["FREE_correct"] is True for row in rows
                ),
                "FREE_wrong": sum(
                    row["FREE_correct"] is False for row in rows
                ),
                "FREE_tie": sum(row["FREE"] == "tie" for row in rows),
                "RESET4_correct": sum(
                    row["RESET4_correct"] is True for row in rows
                ),
                "RESET4_fixed": sum(row["RESET4_fixed"] for row in rows),
                "RESET4_broke": sum(row["RESET4_broke"] for row in rows),
                "TRUE_END_correct": sum(
                    row["TRUE_END_correct"] is True for row in rows
                ),
                "TRUE_END_correct_given_FREE_wrong": sum(
                    row["TRUE_END_correct"] is True for row in free_wrong
                ),
                "TRUE_END_wrong_given_FREE_correct": sum(
                    row["FREE_correct"] is True
                    and row["TRUE_END_correct"] is False
                    for row in rows
                ),
                "TRUE_END_wrong_given_FREE_wrong": sum(
                    row["TRUE_END_correct"] is False for row in free_wrong
                ),
                "TRUE_LAST_VALID_correct": sum(
                    row["last_valid_TRUE_correct"] is True for row in rows
                ),
                "FREE_LAST_VALID_correct": sum(
                    row["last_valid_FREE_correct"] is True for row in rows
                ),
                "TRUE_LAST_VALID_correct_given_FREE_selected_wrong": sum(
                    row["last_valid_TRUE_correct"] is True
                    for row in free_wrong
                ),
                "FREE_wrong_last_valid_bias_source": dict(
                    last_valid_bias
                ),
                "FREE_wrong_k5_bias_source_when_25_step_observed": dict(
                    final_k5_bias
                ),
            }
    timeline_rows = []
    timeline_detail = {}
    for model in MODELS:
        timeline_detail[model] = {}
        for outcome in ("fix", "break"):
            timeline_detail[model][outcome] = {}
            for k in range(1, 6):
                rows = [
                    row
                    for row in per_k_rows
                    if row["model"] == model
                    and row["first25_outcome"] == outcome
                    and row["k"] == k
                    and row["shadow_scoring_observation_available"]
                ]
                detail = {
                    "valid_pairs": len(rows),
                    "preference_disagreement": sum(
                        row["preference_disagreement"] for row in rows
                    ),
                    "A_overestimated": sum(
                        float(row["A_cost_error_FREE_minus_TRUE"]) < 0
                        for row in rows
                    ),
                    "B_underestimated": sum(
                        float(row["B_cost_error_FREE_minus_TRUE"]) > 0
                        for row in rows
                    ),
                }
                timeline_detail[model][outcome][f"k{k}"] = detail
                timeline_rows.append(
                    {
                        "model": model,
                        "first25_outcome": outcome,
                        "k": k,
                        "physical_step": 5 * k,
                        **detail,
                    }
                )
    write_csv(output / "timeline_validity_summary.csv", timeline_rows)

    first_persistent = {}
    for model in MODELS:
        first_persistent[model] = {}
        for outcome in ("fix", "break"):
            starts = []
            for pair_index in range(100):
                payload = timeline_payloads[model][pair_index]
                if payload["outcome"] != outcome:
                    continue
                valid = []
                for k in range(1, 6):
                    step = payload["timeline"][f"k{k}"]["physical_step"]
                    active = all(
                        payload[arm]["success_step"] is None
                        or payload[arm]["success_step"] >= step
                        for arm in ("A", "B")
                    )
                    if active or args.shadow_continuation:
                        valid.append(k)
                start = None
                for position, k in enumerate(valid):
                    suffix = valid[position:]
                    if all(
                        payload["timeline"][f"k{later}"][
                            "free_preference"
                        ]
                        not in ("tie",)
                        and payload["timeline"][f"k{later}"][
                            "true_preference"
                        ]
                        not in ("tie",)
                        and payload["timeline"][f"k{later}"][
                            "free_preference"
                        ]
                        != payload["timeline"][f"k{later}"][
                            "true_preference"
                        ]
                        for later in suffix
                    ):
                        start = k
                        break
                starts.append(start)
            first_persistent[model][outcome] = {
                str(key): value
                for key, value in sorted(
                    Counter(starts).items(),
                    key=lambda item: str(item[0]),
                )
            }
    summary = {
        "classification": "RETROSPECTIVE_T1_FIRST25_RANKING_ATTRIBUTION",
        "blind_confirmation": False,
        "analysis_tier": "T1_DIAGNOSTIC",
        "evidence_reuse": {
            "main_100": "labels previously inspected",
            "confirmation_40": (
                "scene list frozen earlier; aggregate top1 outcomes previously "
                "inspected, so per-time mechanism check is post hoc"
            ),
        },
        "preference_tie_tolerance": PREFERENCE_TOLERANCE,
        "main": {
            "outcome_counts": pairs_payload["outcome_counts"],
            "first_segment_successes": pairs_payload[
                "first_segment_successes"
            ],
            "same_candidate": pairs_payload["same_candidate"],
            "different_candidate_same_prefix": pairs_payload[
                "different_candidate_same_prefix"
            ],
            "different_prefix_same_outcome": pairs_payload[
                "different_prefix_same_outcome"
            ],
            "first25_net_gain": (
                pairs_payload["first_segment_successes"]["B"]
                - pairs_payload["first_segment_successes"]["A"]
            )
            / pairs_payload["pair_count"],
            "first25_paired_bootstrap": dict(
                zip(
                    ("estimate", "ci95_low", "ci95_high"),
                    bootstrap_difference(
                        np.asarray(
                            [pair["B"]["success"] for pair in pairs],
                            dtype=np.int8,
                        ),
                        np.asarray(
                            [pair["A"]["success"] for pair in pairs],
                            dtype=np.int8,
                        ),
                        draws=20000,
                        seed=20261210,
                    ),
                )
            ),
            "first25_exact_mcnemar_p": exact_mcnemar_p(
                pairs_payload["outcome_counts"]["fix"],
                pairs_payload["outcome_counts"]["break"],
            ),
            "fix_with_B_success_at_step_25": success_step_25_fix_b,
            "break_with_A_success_at_step_25": success_step_25_break_a,
            "winner_position_closer": dict(winner_position_closer),
            "winner_angle_closer": dict(winner_angle_closer),
            "first25_to_full_crosswalk": {
                f"{first}->{full}": count
                for (first, full), count in sorted(full_crosswalk.items())
            },
        },
        "integrity": integrity,
        "model_outcomes": model_summary,
        "timeline_valid": timeline_detail,
        "first_persistent_disagreement_k": first_persistent,
        "terminal_alignment": {
            "shadow_continuation_after_success": args.shadow_continuation,
            "physical_outcome_locks_at_first_success": True,
            "post_success_actions_are_used_only_for_same_time_model_scoring": (
                args.shadow_continuation
            ),
            "legacy_terminal_repetition_runs_remain_preserved_but_are_not_primary": (
                args.shadow_continuation
            ),
        },
    }
    model_outcome_rows = []
    for model in MODELS:
        for outcome in ("fix", "break"):
            values = model_summary[model][outcome]
            model_outcome_rows.append(
                {
                    "model": model,
                    "first25_outcome": outcome,
                    **{
                        key: (
                            json.dumps(value, sort_keys=True)
                            if isinstance(value, dict)
                            else value
                        )
                        for key, value in values.items()
                    },
                }
            )
    write_csv(output / "model_outcome_summary.csv", model_outcome_rows)
    fourfold_rows = [
        {
            "outcome": outcome,
            "count": pairs_payload["outcome_counts"][outcome],
            "denominator": pairs_payload["pair_count"],
        }
        for outcome in OUTCOMES
    ]
    write_csv(output / "first25_fourfold.csv", fourfold_rows)
    confirmation = confirmation_summary(args, output)
    summary["confirmation"] = confirmation
    summary["confirmation_timeline"] = confirmation_timeline_analysis(
        args, output
    )
    figure_path = make_core_figure(args, output)
    summary["core_figure"] = str(figure_path)
    write_json(output / "summary.json", summary)
    print(
        json.dumps(
            {
                "output": str(output),
                "integrity_passed": integrity["passed"],
                "first25": summary["main"],
                "model_outcomes": model_summary,
                "confirmation": confirmation,
                "core_figure": str(figure_path),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
