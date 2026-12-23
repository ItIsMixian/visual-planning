#!/usr/bin/env python3
"""Aggregate C-line development/confirmation decisions and mechanism evidence."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from paths import RUN_ROOT, ensure_dir, guarded_write, write_json


OUTPUT = RUN_ROOT / "final_analysis_v5"

SCORE_ROOTS = {
    "development": RUN_ROOT / "candidate_scores_v1/development",
    "confirmation": RUN_ROOT / "candidate_scores_v2/confirmation",
}

REPLAY_ROOTS = {
    "development": RUN_ROOT / "candidate_replay_v2/development",
    "confirmation": RUN_ROOT / "candidate_replay_v3/confirmation",
}

PARENT_MANIFESTS = {
    "development": RUN_ROOT / "parents_v2/parent_manifest_v2.json",
    "confirmation": (
        RUN_ROOT
        / "parents_v8/parent_manifest_v8_scored_confirmation.json"
    ),
}


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def parse_float(value):
    if value in ("", None, "None", "nan"):
        return None
    return float(value)


def load_replay_summary(split: str) -> dict:
    root = REPLAY_ROOTS[split]
    summary_path = root / "summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))
    receipt_paths = sorted(root.glob("t*.json"))
    results = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in receipt_paths
    ]
    shard_summaries = sorted(root.glob("summary_shard_*.json"))
    if shard_summaries:
        for path in shard_summaries:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("status") != "completed":
                raise RuntimeError(
                    "Incomplete replay shard: %s" % path
                )
    if not results:
        raise FileNotFoundError(
            "No replay summary or receipts under %s" % root
        )
    return {
        "status": "completed",
        "parents": len(results),
        "valid_expert_parents": sum(
            bool(row.get("expert_success")) for row in results
        ),
        "candidates": sum(int(row["candidates"]) for row in results),
        "ever_success_candidates": sum(
            int(row["ever_success_candidates"]) for row in results
        ),
        "fixed25_success_candidates": sum(
            int(row["fixed25_success_candidates"]) for row in results
        ),
        "results": results,
        "source": "reconstructed_from_per_parent_receipts",
    }


def sign_flip_p(values: np.ndarray, seed: int = 20261215) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    observed = float(values.mean())
    rng = np.random.default_rng(seed)
    hits = 0
    repeats = 200_000
    for _ in range(repeats):
        sampled = float(
            (values * rng.choice([-1, 1], size=len(values))).mean()
        )
        hits += abs(sampled) >= abs(observed) - 1e-15
    return observed, (hits + 1) / (repeats + 1)


def parent_bootstrap_ci(
    values: list[float], seed: int, repeats: int = 10000
):
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0 or float(array.std()) == 0:
        return None
    rng = np.random.default_rng(seed)
    samples = rng.choice(
        array, size=(repeats, len(array)), replace=True
    ).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(
        np.quantile(samples, 0.975)
    )


def main() -> int:
    ensure_dir(OUTPUT)
    splits = ("development", "confirmation")
    evaluation_rows = []
    paired_by_split = {}
    summaries = {}
    for split in splits:
        root = SCORE_ROOTS[split]
        rows = read_csv(root / "evaluator_summary.csv")
        evaluation_rows.extend({"split": split, **row} for row in rows)
        paired_by_split[split] = json.loads(
            (root / "paired_comparisons.json").read_text(encoding="utf-8")
        )
        summaries[split] = json.loads(
            (root / "summary.json").read_text(encoding="utf-8")
        )
    with guarded_write(OUTPUT / "evaluator_comparison.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(evaluation_rows[0]))
        writer.writeheader()
        writer.writerows(evaluation_rows)

    task_map = {}
    for manifest_path in PARENT_MANIFESTS.values():
        parent_manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        task_map.update(
            {
                row["parent_key"]: int(row["task_id"])
                for row in parent_manifest["parents"]
            }
        )
    by_task = []
    for split in splits:
        parent_rows = read_csv(
            SCORE_ROOTS[split] / "per_parent_metrics.csv"
        )
        grouped = defaultdict(list)
        for row in parent_rows:
            grouped[
                (
                    row["label"],
                    row["evaluator"],
                    task_map[row["parent_key"]],
                )
            ].append(row)
        for (label, evaluator, task_id), rows in sorted(grouped.items()):
            by_task.append(
                {
                    "split": split,
                    "label": label,
                    "evaluator": evaluator,
                    "task_id": task_id,
                    "parents": len(rows),
                    "top1_rate": float(
                        np.mean([float(row["top1"]) for row in rows])
                    ),
                    "top5_rate": float(
                        np.mean([float(row["top5"]) for row in rows])
                    ),
                    "mean_best_success_rank": float(
                        np.mean(
                            [
                                float(row["best_success_rank"])
                                for row in rows
                                if parse_float(row["best_success_rank"])
                                is not None
                            ]
                        )
                    )
                    if any(
                        parse_float(row["best_success_rank"]) is not None
                        for row in rows
                    )
                    else None,
                    "mean_task_distance_regret": float(
                        np.mean(
                            [
                                float(row["task_distance_regret"])
                                for row in rows
                            ]
                        )
                    ),
                }
            )
    with guarded_write(OUTPUT / "evaluator_by_task.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(by_task[0]))
        writer.writeheader()
        writer.writerows(by_task)

    source_counts = []
    coverage = {}
    for split in splits:
        candidates = read_csv(
            SCORE_ROOTS[split] / "per_candidate_metrics.csv"
        )
        grouped = defaultdict(list)
        for row in candidates:
            kind = (
                "natural_cem"
                if row["source"] == "natural_cem_final_round"
                else row["source"].split("_")[0]
            )
            grouped[kind].append(row)
        for kind, rows in sorted(grouped.items()):
            source_counts.append(
                {
                    "split": split,
                    "source_family": kind,
                    "candidates": len(rows),
                    "ever_success": sum(
                        row["ever_success"] == "True" for row in rows
                    ),
                    "fixed25_success": sum(
                        row["fixed25_success"] == "True" for row in rows
                    ),
                    "mean_E1": float(
                        np.mean([float(row["E1"]) for row in rows])
                    ),
                    "mean_E5_pred": float(
                        np.mean([float(row["E5_pred"]) for row in rows])
                    ),
                }
            )
        replay_summary = load_replay_summary(split)
        coverage[split] = {
            "parents": len(replay_summary["results"]),
            "ever_success_candidates": replay_summary[
                "ever_success_candidates"
            ],
            "fixed25_success_candidates": replay_summary[
                "fixed25_success_candidates"
            ],
            "parents_with_ever_success": sum(
                row["ever_success_candidates"] > 0
                for row in replay_summary["results"]
            ),
            "parents_with_fixed25_success": sum(
                row["fixed25_success_candidates"] > 0
                for row in replay_summary["results"]
            ),
        }
    with guarded_write(OUTPUT / "candidate_source_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source_counts[0]))
        writer.writeheader()
        writer.writerows(source_counts)

    controlled = {}
    for split in splits:
        path = RUN_ROOT / f"controlled_latent_v1/{split}/summary.json"
        if path.exists():
            controlled[split] = json.loads(path.read_text(encoding="utf-8"))
    pushT = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "reports/wm_decision_failure_c_v1/"
            "pusht_pre_success_order_v4/summary.json"
        ).read_text(encoding="utf-8")
    )

    def metric(split: str, label: str, evaluator: str, key: str):
        for row in evaluation_rows:
            if (
                row["split"] == split
                and row["label"] == label
                and row["evaluator"] == evaluator
            ):
                return parse_float(row[key])
        raise KeyError((split, label, evaluator, key))

    gate_c_confirm = paired_by_split["confirmation"][
        "E5_pred_minus_E1_ever_success"
    ]
    gate_c_pass = bool(
        gate_c_confirm["mean_difference"] >= 0.10
        and gate_c_confirm["bootstrap_cluster_ci"]
        and gate_c_confirm["bootstrap_cluster_ci"][0] > 0
    )
    gate_b_pass = bool(
        metric("development", "ever_success", "E8", "top1_rate")
        - metric("development", "ever_success", "E1", "top1_rate")
        >= 0.10
    )
    natural_summary = []
    natural_conf_parent = {}
    for split in splits:
        parent_rows = read_csv(
            SCORE_ROOTS[split] / "per_parent_metrics.csv"
        )
        for evaluator in ("E1", "E2", "E3", "E4", "E5_true", "E5_pred", "E6", "E7", "E8"):
            selected = [
                row
                for row in parent_rows
                if row["label"] == "ever_success"
                and row["evaluator"] == evaluator
            ]
            coverage_rows = [
                row
                for row in selected
                if int(float(row["natural_successful_candidates"] or 0)) > 0
            ]
            natural_top1 = sum(
                row["natural_selected_success"] == "True"
                for row in selected
            )
            natural_summary.append(
                {
                    "split": split,
                    "evaluator": evaluator,
                    "parents": len(selected),
                    "coverage_parents": len(coverage_rows),
                    "top1_successes": natural_top1,
                    "top1_rate": natural_top1 / len(selected),
                    "conditional_top1_successes": sum(
                        row["natural_selected_success"] == "True"
                        for row in coverage_rows
                    ),
                    "conditional_top1_rate": (
                        sum(
                            row["natural_selected_success"] == "True"
                            for row in coverage_rows
                        )
                        / len(coverage_rows)
                        if coverage_rows
                        else None
                    ),
                }
            )
            if split == "confirmation":
                natural_conf_parent[evaluator] = {
                    row["parent_key"]: row["natural_selected_success"] == "True"
                    for row in selected
                }
    with guarded_write(OUTPUT / "natural_candidate_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(natural_summary[0])
        )
        writer.writeheader()
        writer.writerows(natural_summary)
    natural_diffs = np.asarray(
        [
            int(natural_conf_parent["E5_pred"][key])
            - int(natural_conf_parent["E1"][key])
            for key in natural_conf_parent["E1"]
        ],
        dtype=np.float64,
    )
    natural_mean, natural_p = sign_flip_p(natural_diffs)
    natural_gate_c_pass = bool(
        natural_mean >= 0.10
        and parent_bootstrap_ci(list(natural_diffs), 20261214)
        and parent_bootstrap_ci(list(natural_diffs), 20261214)[0] > 0
    )
    e1_conf = metric(
        "confirmation", "ever_success", "E1", "top1_rate"
    )
    e5p_conf = metric(
        "confirmation", "ever_success", "E5_pred", "top1_rate"
    )
    e5t_conf = metric(
        "confirmation", "ever_success", "E5_true", "top1_rate"
    )
    e8_conf = metric(
        "confirmation", "ever_success", "E8", "top1_rate"
    )
    decision = {
        "status": "COMPLETED",
        "gate_a": json.loads(
            (RUN_ROOT / "parents_v2/summary.json").read_text(
                encoding="utf-8"
            )
        )["gate_a_pass"],
        "gate_b": {
            "pass": gate_b_pass,
            "rule": "E8-E1 development top1 >= 10pp",
            "development_E1_top1": metric(
                "development", "ever_success", "E1", "top1_rate"
            ),
            "development_E8_top1": metric(
                "development", "ever_success", "E8", "top1_rate"
            ),
        },
        "gate_c": {
            "pass": gate_c_pass,
            "natural_only_pass": natural_gate_c_pass,
            "natural_only_paired": {
                "mean_difference": natural_mean,
                "bootstrap_cluster_ci": parent_bootstrap_ci(
                    list(natural_diffs), 20261214
                ),
                "sign_flip_p": natural_p,
                "fixed": int(np.sum(natural_diffs > 0)),
                "broken": int(np.sum(natural_diffs < 0)),
                "tie": int(np.sum(natural_diffs == 0)),
            },
            "rule": "confirmation E5_pred-E1 top1 >=10pp and cluster CI low>0",
            "confirmation_E1_top1": e1_conf,
            "confirmation_E5_pred_top1": e5p_conf,
            "confirmation_E5_true_top1": e5t_conf,
            "confirmation_E8_top1": e8_conf,
            "paired": gate_c_confirm,
        },
        "coverage": coverage,
        "data_provenance": {
            split: {
                "scores": str(SCORE_ROOTS[split]),
                "replays": str(REPLAY_ROOTS[split]),
                "parent_manifest": str(PARENT_MANIFESTS[split]),
            }
            for split in splits
        },
        "confirmation_status": "ENGINEERING_CORRECTED_CONFIRMATION_RERUN",
        "confirmation_limitation": (
            "The 20 confirmation parents were selected using the retained "
            "engineering-pilot expert replay and their pilot model scores were "
            "inspected before this integrated rerun. All pilot candidate pools, "
            "model inputs and outcomes are ignored; scores below come only from "
            "candidate_scores_v2 and replay outcomes only from "
            "candidate_replay_v3. This is not a never-inspected fresh cohort."
        ),
        "E1_generation_vs_rescore": {
            split: summaries[split]["E1_generation_vs_rescore"]
            for split in splits
        },
        "controlled_latent": controlled,
        "pusht_pre_success_order": pushT,
        "new_cube_model_interface_bug_evidence": (
            "E1 fresh rescoring differs from candidate-generation reported "
            "costs; all primary E1 values are from a fresh fixed model call."
        ),
        "cross_model_scope": (
            "LeWM has a legal Cube-double checkpoint. DINO/JEPA legal local "
            "checkpoints are PushT-only and were not forced onto Cube-double. "
            "Cross-model evidence therefore comes from the PushT pre-success "
            "order intervention."
        ),
        "anygoal_ab": "NOT_MODIFIED_NOT_RERUN",
    }
    if gate_c_pass and natural_gate_c_pass:
        decision["route_judgment"] = "RESTORE_DEPLOYABLE_READOUT_VALIDATE"
        decision["next_action"] = (
            "Run one frozen-readout closed-loop pilot on new parent states; "
            "only a positive full-task gain with E and P gates authorizes "
            "method work."
        )
    elif gate_c_pass:
        decision["route_judgment"] = "CANDIDATE_CONSTRUCTION_DEPENDENT"
        decision["next_action"] = (
            "The readout gain on the mixed diagnostic pool does not transfer "
            "to the natural CEM candidates. Do not deploy or tune it."
        )
    else:
        decision["route_judgment"] = "STOP_CURRENT_READOUT_REPAIR"
        decision["next_action"] = (
            "Do not deploy or tune the readout. Retain mechanism evidence."
        )
    write_json(OUTPUT / "decision.json", decision)
    print(json.dumps(decision, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
