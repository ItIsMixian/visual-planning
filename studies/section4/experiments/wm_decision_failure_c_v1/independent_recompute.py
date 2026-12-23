#!/usr/bin/env python3
"""Recompute C-line ranking statistics from candidate-level rows.

This script intentionally does not read evaluator_summary.json,
per_parent_metrics.csv, candidate_scores/*/summary.json or any cached paired
comparison. It starts from per-candidate scores and true outcomes, performs the
ranking and paired statistics itself, and separately validates raw arrays.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import beta

from paths import RUN_ROOT, ensure_dir, guarded_write, write_json


EVALUATORS = (
    "E1",
    "E2",
    "E3",
    "E4",
    "E5_true",
    "E5_pred",
    "E6",
    "E7",
    "E8",
)
LABELS = ("ever_success", "fixed25_success")
SPLITS = ("development", "confirmation")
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
OUTPUT = RUN_ROOT / "independent_recompute_v2"


def read_candidate_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_bool(value):
    if value in (True, False):
        return bool(value)
    if value == "True":
        return True
    if value == "False":
        return False
    raise ValueError("Unexpected bool: %r" % (value,))


def parse_optional_float(value):
    if value in ("", None, "None", "nan"):
        return None
    return float(value)


def rankdata(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1)
        start = end
    return ranks


def spearman(score, task_distance):
    score = np.asarray(score, dtype=np.float64)
    task_distance = np.asarray(task_distance, dtype=np.float64)
    if score.std() == 0 or task_distance.std() == 0:
        return None
    return float(np.corrcoef(rankdata(score), rankdata(task_distance))[0, 1])


def stable_ranking(score):
    score = np.asarray(score, dtype=np.float64)
    return np.arange(len(score), dtype=np.int64)[
        np.argsort(score, kind="stable")
    ]


def ranking_metrics(score, success, task_distance):
    success = np.asarray(success, dtype=bool)
    task_distance = np.asarray(task_distance, dtype=np.float64)
    order = stable_ranking(score)
    selected = int(order[0])
    successful_indices = np.flatnonzero(success)
    best_rank = None
    best_index = None
    if len(successful_indices):
        best_index = int(
            successful_indices[np.argmin(score[successful_indices])]
        )
        best_rank = 1 + int(np.sum(score < score[best_index]))
    return {
        "selected_index": selected,
        "selected_success": bool(success[selected]),
        "best_success_rank": best_rank,
        "task_distance_regret": float(
            task_distance[selected] - task_distance.min()
        ),
        "top1": int(success[order[0]]),
        "top5": int(success[order[:5]].any()),
        "top10": int(success[order[:10]].any()),
        "top20": int(success[order[:20]].any()),
        "top50": int(success[order[:50]].any()),
        "spearman_task_distance": spearman(score, task_distance),
        "fixed_over": (
            None
            if best_index is None
            else int((not success[selected]) and success[best_index])
        ),
        "broken_by": (
            None
            if best_index is None
            else int(success[selected] and (not success[best_index]))
        ),
    }


def expected_random_topk(success_count, pool_size, k):
    success_count = int(success_count)
    if success_count <= 0:
        return 0.0
    if k >= pool_size:
        return 1.0
    if pool_size - success_count < k:
        return 1.0
    return 1.0 - math.comb(pool_size - success_count, k) / math.comb(
        pool_size, k
    )


def clopper_pearson(successes, total, alpha=0.05):
    successes = int(successes)
    total = int(total)
    if total <= 0:
        return None
    lower = (
        0.0
        if successes == 0
        else float(beta.ppf(alpha / 2, successes, total - successes + 1))
    )
    upper = (
        1.0
        if successes == total
        else float(
            beta.ppf(
                1 - alpha / 2, successes + 1, total - successes
            )
        )
    )
    return lower, upper


def exact_sign_flip_p(values):
    values = np.asarray(values, dtype=np.float64)
    observed = abs(float(values.sum()))
    totals = {}
    totals[0.0] = 1
    for value in values:
        next_totals = defaultdict(int)
        for total, count in totals.items():
            next_totals[total + float(value)] += count
            next_totals[total - float(value)] += count
        totals = next_totals
    hits = sum(
        count
        for total, count in totals.items()
        if abs(total) >= observed - 1e-12
    )
    return float(hits / (2 ** len(values)))


def monte_carlo_sign_flip_p(values, repeats=500000, seed=20261216):
    values = np.asarray(values, dtype=np.float64)
    observed = abs(float(values.sum()))
    rng = np.random.default_rng(seed)
    hits = 0
    block = 20000
    while repeats:
        count = min(block, repeats)
        signs = rng.choice((-1.0, 1.0), size=(count, len(values)))
        totals = np.abs(signs @ values)
        hits += int(np.sum(totals >= observed - 1e-12))
        repeats -= count
    return float((hits + 1) / (500000 + 1))


def sign_flip_p(values):
    if len(values) <= 20:
        return exact_sign_flip_p(values), "exact_enumeration"
    return monte_carlo_sign_flip_p(values), "monte_carlo_500k"


def cluster_bootstrap_mean_ci(values, seed, repeats=20000):
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return None
    if float(values.std()) == 0:
        return None
    rng = np.random.default_rng(seed)
    means = rng.choice(
        values, size=(repeats, len(values)), replace=True
    ).mean(axis=1)
    return (
        float(np.quantile(means, 0.025)),
        float(np.quantile(means, 0.975)),
    )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing empty CSV for %s" % path)
    with guarded_write(path, "create").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def grouped_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["parent_key"]].append(row)
    for parent_rows in grouped.values():
        parent_rows.sort(key=lambda row: int(row["candidate_index"]))
    return dict(grouped)


def candidate_validation(split):
    score_rows = read_candidate_rows(
        SCORE_ROOTS[split] / "per_candidate_metrics.csv"
    )
    grouped = grouped_rows(score_rows)
    manifest = json.loads(
        PARENT_MANIFESTS[split].read_text(encoding="utf-8")
    )
    expected_parents = {
        row["parent_key"]
        for row in manifest["parents"]
        if row["split"] == split
    }
    errors = []
    if set(grouped) != expected_parents:
        errors.append(
            {
                "kind": "parent_set_mismatch",
                "expected": sorted(expected_parents),
                "observed": sorted(grouped),
            }
        )
    candidate_counts = {}
    replay_hashes = {}
    pool_hashes = {}
    for parent_key in sorted(expected_parents):
        rows = grouped.get(parent_key, [])
        candidate_counts[parent_key] = len(rows)
        replay_path = REPLAY_ROOTS[split] / (parent_key + ".npz")
        pool_root = (
            RUN_ROOT / "candidate_pools_v2/confirmation"
            if split == "confirmation"
            else RUN_ROOT / "candidate_pools_v1/development"
        )
        pool_path = pool_root / (parent_key + ".npz")
        if not replay_path.exists() or not pool_path.exists():
            errors.append(
                {
                    "kind": "missing_raw_file",
                    "parent_key": parent_key,
                    "replay_exists": replay_path.exists(),
                    "pool_exists": pool_path.exists(),
                }
            )
            continue
        replay_hashes[parent_key] = sha256(replay_path)
        pool_hashes[parent_key] = sha256(pool_path)
        with np.load(replay_path, allow_pickle=True) as replay:
            with np.load(pool_path, allow_pickle=True) as pool:
                n = len(replay["ever_success"])
                if n != len(rows):
                    errors.append(
                        {
                            "kind": "candidate_count_mismatch",
                            "parent_key": parent_key,
                            "csv": len(rows),
                            "replay": n,
                        }
                    )
                replay_source = np.asarray(replay["source"], dtype=str)
                pool_source = np.asarray(pool["source"], dtype=str)
                csv_source = np.asarray(
                    [row["source"] for row in rows], dtype=str
                )
                if not (
                    np.array_equal(replay_source, pool_source)
                    and np.array_equal(replay_source, csv_source)
                ):
                    errors.append(
                        {
                            "kind": "candidate_source_order_mismatch",
                            "parent_key": parent_key,
                        }
                    )
                csv_ever = np.asarray(
                    [parse_bool(row["ever_success"]) for row in rows],
                    dtype=bool,
                )
                if not np.array_equal(
                    csv_ever,
                    np.asarray(replay["ever_success"], dtype=bool),
                ):
                    errors.append(
                        {
                            "kind": "ever_success_mismatch",
                            "parent_key": parent_key,
                        }
                    )
                numeric_arrays = {
                    "replay_endpoint_state": replay["endpoint_state"],
                    "replay_endpoint_qpos": replay["endpoint_qpos"],
                    "replay_endpoint_qvel": replay["endpoint_qvel"],
                    "pool_actions": pool["actions"],
                    "pool_predicted_cost": pool["predicted_cost"],
                }
                for name, values in numeric_arrays.items():
                    if not np.isfinite(values).all():
                        errors.append(
                            {
                                "kind": "nonfinite_raw_values",
                                "parent_key": parent_key,
                                "array": name,
                            }
                        )
        for row in rows:
            for field in ("E1", "E2", "E3", "E4", "E5_true", "E5_pred", "E6", "E7", "E8", "task_distance"):
                value = float(row[field])
                if not math.isfinite(value):
                    errors.append(
                        {
                            "kind": "nonfinite_candidate_score",
                            "parent_key": parent_key,
                            "candidate_index": row["candidate_index"],
                            "field": field,
                        }
                    )
    return {
        "split": split,
        "candidate_rows": len(score_rows),
        "parents": len(grouped),
        "expected_parents": len(expected_parents),
        "candidate_counts": candidate_counts,
        "errors": errors,
        "pass": len(errors) == 0,
        "candidate_csv_sha256": sha256(
            SCORE_ROOTS[split] / "per_candidate_metrics.csv"
        ),
        "replay_sha256": replay_hashes,
        "pool_sha256": pool_hashes,
    }


def recompute_split(split, rows):
    grouped = grouped_rows(rows)
    parent_rows = []
    evaluator_parent_rows = []
    natural_parent_rows = []
    source_rows = []
    for parent_key in sorted(grouped):
        parent = grouped[parent_key]
        sources = np.asarray([row["source"] for row in parent], dtype=str)
        task_distance = np.asarray(
            [float(row["task_distance"]) for row in parent],
            dtype=np.float64,
        )
        for source_family in ("all", "natural_cem", "artificial"):
            if source_family == "all":
                subset = np.ones(len(parent), dtype=bool)
                subset_name = "all"
            elif source_family == "natural_cem":
                subset = sources == "natural_cem_final_round"
                subset_name = "natural_cem"
            else:
                subset = sources != "natural_cem_final_round"
                subset_name = "artificial"
            for label in LABELS:
                success = np.asarray(
                    [parse_bool(row[label]) for row in parent], dtype=bool
                )
                source_rows.append(
                    {
                        "split": split,
                        "parent_key": parent_key,
                        "source_family": subset_name,
                        "label": label,
                        "candidates": int(subset.sum()),
                        "successes": int(success[subset].sum()),
                    }
                )
        for label in LABELS:
            success = np.asarray(
                [parse_bool(row[label]) for row in parent], dtype=bool
            )
            for evaluator in EVALUATORS:
                score = np.asarray(
                    [float(row[evaluator]) for row in parent],
                    dtype=np.float64,
                )
                metrics = ranking_metrics(score, success, task_distance)
                row = {
                    "split": split,
                    "parent_key": parent_key,
                    "label": label,
                    "evaluator": evaluator,
                    "candidates": len(parent),
                    "successful_candidates": int(success.sum()),
                    **metrics,
                }
                evaluator_parent_rows.append(row)
                if label == "ever_success":
                    parent_rows.append(row)
            for metric in ("top1", "top5", "top10", "top20", "top50"):
                k = int(metric[3:])
                value = expected_random_topk(
                    int(success.sum()), len(success), k
                )
                natural_parent_rows.append(
                    {
                        "split": split,
                        "parent_key": parent_key,
                        "label": label,
                        "evaluator": "E9_random_exact",
                        "candidates_all": len(parent),
                        "candidates_pool": len(success),
                        "successes_pool": int(success.sum()),
                        "metric": metric,
                        "value": value,
                    }
                )

    evaluator_summary = []
    for label in LABELS:
        for evaluator in EVALUATORS + ("E9_random_exact",):
            selected = [
                row
                for row in evaluator_parent_rows
                if row["label"] == label and row["evaluator"] == evaluator
            ]
            if evaluator == "E9_random_exact":
                exact = [
                    row
                    for row in natural_parent_rows
                    if row["label"] == label
                ]
                by_metric = defaultdict(list)
                for row in exact:
                    by_metric[row["metric"]].append(row["value"])
                top1_values = by_metric["top1"]
                summary = {
                    "split": split,
                    "label": label,
                    "evaluator": evaluator,
                    "parents": len(top1_values),
                    "top1_successes": float(np.sum(top1_values)),
                    "top1_rate": float(np.mean(top1_values)),
                    "top5_rate": float(np.mean(by_metric["top5"])),
                    "top10_rate": float(np.mean(by_metric["top10"])),
                    "top20_rate": float(np.mean(by_metric["top20"])),
                    "top50_rate": float(np.mean(by_metric["top50"])),
                    "mean_best_success_rank": None,
                    "mean_task_distance_regret": None,
                    "mean_spearman": None,
                }
            else:
                successes = sum(int(row["top1"]) for row in selected)
                exact_ci = clopper_pearson(successes, len(selected))
                summary = {
                    "split": split,
                    "label": label,
                    "evaluator": evaluator,
                    "parents": len(selected),
                    "top1_successes": successes,
                    "top1_rate": successes / len(selected),
                    "top1_exact_ci_low": exact_ci[0],
                    "top1_exact_ci_high": exact_ci[1],
                    "top5_rate": float(
                        np.mean([row["top5"] for row in selected])
                    ),
                    "top10_rate": float(
                        np.mean([row["top10"] for row in selected])
                    ),
                    "top20_rate": float(
                        np.mean([row["top20"] for row in selected])
                    ),
                    "top50_rate": float(
                        np.mean([row["top50"] for row in selected])
                    ),
                    "mean_best_success_rank": float(
                        np.mean(
                            [
                                row["best_success_rank"]
                                for row in selected
                                if row["best_success_rank"] is not None
                            ]
                        )
                    ),
                    "mean_task_distance_regret": float(
                        np.mean(
                            [
                                row["task_distance_regret"]
                                for row in selected
                            ]
                        )
                    ),
                    "mean_spearman": float(
                        np.mean(
                            [
                                row["spearman_task_distance"]
                                for row in selected
                                if row["spearman_task_distance"] is not None
                            ]
                        )
                    ),
                }
            evaluator_summary.append(summary)

    paired = {}
    for comparison in ("E2", "E3", "E4", "E5_true", "E5_pred", "E6", "E7", "E8"):
        for label in LABELS:
            lookup = {
                row["parent_key"]: int(row["top1"])
                for row in evaluator_parent_rows
                if row["label"] == label and row["evaluator"] == comparison
            }
            baseline = {
                row["parent_key"]: int(row["top1"])
                for row in evaluator_parent_rows
                if row["label"] == label and row["evaluator"] == "E1"
            }
            keys = sorted(lookup)
            differences = np.asarray(
                [lookup[key] - baseline[key] for key in keys],
                dtype=np.float64,
            )
            p_value, p_method = sign_flip_p(differences)
            paired[comparison + "_minus_E1_" + label] = {
                "clusters": len(keys),
                "mean_difference": float(differences.mean()),
                "fixed": int(np.sum(differences > 0)),
                "broken": int(np.sum(differences < 0)),
                "tie": int(np.sum(differences == 0)),
                "bootstrap_cluster_ci": cluster_bootstrap_mean_ci(
                    differences,
                    seed=20261217
                    + int(
                        hashlib.sha256(
                            (comparison + label).encode("utf-8")
                        ).hexdigest()[:8],
                        16,
                    ),
                ),
                "bootstrap_note": (
                    "null: all parent differences identical; interval is "
                    "not interpreted as population certainty"
                    if float(differences.std()) == 0
                    else "parent-clustered percentile bootstrap"
                ),
                "sign_flip_p": p_value,
                "sign_flip_method": p_method,
            }

    natural_summary = []
    for evaluator in EVALUATORS:
        selected = [
            row for row in parent_rows if row["evaluator"] == evaluator
        ]
        natural_by_parent = {}
        for parent_row in selected:
            parent_key = parent_row["parent_key"]
            parent = grouped[parent_key]
            natural_mask = np.asarray(
                [
                    row["source"] == "natural_cem_final_round"
                    for row in parent
                ],
                dtype=bool,
            )
            success = np.asarray(
                [parse_bool(row["ever_success"]) for row in parent],
                dtype=bool,
            )[natural_mask]
            score = np.asarray(
                [float(row[evaluator]) for row in parent],
                dtype=np.float64,
            )[natural_mask]
            distance = np.asarray(
                [float(row["task_distance"]) for row in parent],
                dtype=np.float64,
            )[natural_mask]
            natural_by_parent[parent_key] = {
                "top1": int(
                    ranking_metrics(score, success, distance)["top1"]
                ),
                "has_success": int(bool(success.any())),
            }
        for coverage_conditional in (False, True):
            if coverage_conditional:
                selected_for_rate = [
                    row
                    for row in selected
                    if natural_by_parent[row["parent_key"]][
                        "has_success"
                    ]
                ]
                name = "coverage_positive_parents"
            else:
                selected_for_rate = selected
                name = "all_parents"
            successes = sum(
                natural_by_parent[row["parent_key"]]["top1"]
                for row in selected_for_rate
            )
            coverage_parents = sum(
                natural_by_parent[row["parent_key"]]["has_success"]
                for row in selected_for_rate
            )
            natural_summary.append(
                {
                    "split": split,
                    "evaluator": evaluator,
                    "population": name,
                    "parents": len(selected_for_rate),
                    "top1_successes": successes,
                    "top1_rate": (
                        successes / len(selected_for_rate)
                        if selected_for_rate
                        else None
                    ),
                    "parents_with_natural_success": coverage_parents,
                }
            )

    source_summary = []
    source_grouped = defaultdict(list)
    for row in source_rows:
        source_grouped[
            (
                row["label"],
                row["source_family"],
            )
        ].append(row)
    for (label, source_family), selected in sorted(source_grouped.items()):
        source_summary.append(
            {
                "split": split,
                "label": label,
                "source_family": source_family,
                "parents": len(selected),
                "candidates": sum(row["candidates"] for row in selected),
                "successes": sum(row["successes"] for row in selected),
            }
        )
    return (
        evaluator_summary,
        evaluator_parent_rows,
        natural_summary,
        source_summary,
        paired,
        natural_parent_rows,
    )


def main():
    ensure_dir(OUTPUT)
    all_evaluator = []
    all_parent = []
    all_natural = []
    all_source = []
    all_random = []
    paired = {}
    validation = {}
    generation_diagnostics = {}
    candidate_rows = {}
    for split in SPLITS:
        validation[split] = candidate_validation(split)
        rows = read_candidate_rows(
            SCORE_ROOTS[split] / "per_candidate_metrics.csv"
        )
        candidate_rows[split] = rows
        (
            evaluator_rows,
            parent_rows,
            natural_rows,
            source_rows,
            paired_rows,
            random_rows,
        ) = recompute_split(split, rows)
        all_evaluator.extend(evaluator_rows)
        all_parent.extend(parent_rows)
        all_natural.extend(natural_rows)
        all_source.extend(source_rows)
        all_random.extend(random_rows)
        paired[split] = paired_rows
        generation_delta = np.asarray(
            [float(row["E1_rescore_abs_delta"]) for row in rows],
            dtype=np.float64,
        )
        generation_diagnostics[split] = {
            "candidates": len(rows),
            "max_abs_delta": float(generation_delta.max()),
            "mean_abs_delta": float(generation_delta.mean()),
            "exact_zero": int(np.sum(generation_delta == 0)),
        }

    write_csv(OUTPUT / "evaluator_recomputed.csv", all_evaluator)
    write_csv(
        OUTPUT / "per_parent_recomputed.csv", all_parent
    )
    write_csv(OUTPUT / "natural_recomputed.csv", all_natural)
    write_csv(OUTPUT / "candidate_source_recomputed.csv", all_source)
    write_csv(OUTPUT / "random_exact_recomputed.csv", all_random)
    write_json(OUTPUT / "paired_recomputed.json", paired)
    write_json(OUTPUT / "validation.json", validation)
    write_json(
        OUTPUT / "generation_vs_rescore_diagnostic.json",
        generation_diagnostics,
    )

    confirmation_paired = paired["confirmation"]
    gate = confirmation_paired["E5_pred_minus_E1_ever_success"]
    natural_confirmation = [
        row
        for row in all_natural
        if row["split"] == "confirmation"
        and row["population"] == "all_parents"
    ]
    natural_by_evaluator = {
        row["evaluator"]: row for row in natural_confirmation
    }
    natural_lookup = {}
    for row in all_parent:
        if row["split"] != "confirmation":
            continue
        parent_key = row["parent_key"]
        if parent_key not in natural_lookup:
            natural_lookup[parent_key] = {}
        natural_lookup[parent_key][row["evaluator"]] = row
    # The natural-only parent paired vector must be recomputed directly.
    grouped = grouped_rows(
        [
            row
            for row in candidate_rows["confirmation"]
            if row["source"] == "natural_cem_final_round"
        ]
    )
    natural_differences = []
    for parent_key in sorted(grouped):
        parent = grouped[parent_key]
        success = np.asarray(
            [parse_bool(row["ever_success"]) for row in parent],
            dtype=bool,
        )
        distance = np.asarray(
            [float(row["task_distance"]) for row in parent],
            dtype=np.float64,
        )
        e1 = ranking_metrics(
            np.asarray([float(row["E1"]) for row in parent]),
            success,
            distance,
        )["top1"]
        e5 = ranking_metrics(
            np.asarray([float(row["E5_pred"]) for row in parent]),
            success,
            distance,
        )["top1"]
        natural_differences.append(e5 - e1)
    p_value, p_method = sign_flip_p(natural_differences)
    natural_paired = {
        "clusters": len(natural_differences),
        "mean_difference": float(np.mean(natural_differences)),
        "fixed": int(np.sum(np.asarray(natural_differences) > 0)),
        "broken": int(np.sum(np.asarray(natural_differences) < 0)),
        "tie": int(np.sum(np.asarray(natural_differences) == 0)),
        "bootstrap_cluster_ci": cluster_bootstrap_mean_ci(
            natural_differences, seed=20261218
        ),
        "sign_flip_p": p_value,
        "sign_flip_method": p_method,
    }
    decision = {
        "status": "COMPLETED_INDEPENDENT_CANDIDATE_LEVEL_RECOMPUTE",
        "validation_all_pass": all(
            payload["pass"] for payload in validation.values()
        ),
        "gate_c_mixed_pool": {
            "pass": bool(
                gate["mean_difference"] >= 0.10
                and gate["bootstrap_cluster_ci"] is not None
                and gate["bootstrap_cluster_ci"][0] > 0
            ),
            "paired": gate,
        },
        "gate_c_natural_only": {
            "pass": bool(
                natural_paired["mean_difference"] >= 0.10
                and natural_paired["bootstrap_cluster_ci"] is not None
                and natural_paired["bootstrap_cluster_ci"][0] > 0
            ),
            "paired": natural_paired,
            "confirmation_evaluators": natural_by_evaluator,
        },
        "confirmation_status": (
            "ENGINEERING_CORRECTED_CONFIRMATION_RERUN"
        ),
        "generation_vs_rescore": generation_diagnostics,
        "note": (
            "Statistics start from candidate-level scores and raw replay "
            "arrays. All-identical paired clusters use a null bootstrap "
            "interval and exact/Monte-Carlo sign-flip tests instead of a "
            "degenerate percentile interval."
        ),
    }
    write_json(OUTPUT / "decision.json", decision)
    print(json.dumps(decision, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
