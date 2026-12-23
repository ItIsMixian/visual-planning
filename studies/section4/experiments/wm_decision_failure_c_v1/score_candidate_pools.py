#!/usr/bin/env python3
"""Score true and predicted endpoints with E1-E9 diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "5")

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import beta

from paths import (
    DATASET,
    DINOV2_WEIGHTS,
    LEWM_POLICY,
    OGBENCH_SCRIPTS,
    OGBENCH_VENDOR,
    RUN_ROOT,
    SAGE_ROOT,
    ensure_dir,
    guarded_write,
    sha256,
    write_json,
)


sys.path[:0] = [
    str(OGBENCH_SCRIPTS),
    str(SAGE_ROOT),
    str(OGBENCH_VENDOR),
]
from evaluate_cube_double_basecem_pilot import (  # noqa: E402
    compute_action_stats,
    make_model,
    transform_pixels,
)
from sage.eval.cube import FixedScaler, image_transform  # noqa: E402


EVALUATORS = ("E1", "E2", "E3", "E4", "E5_true", "E5_pred", "E6", "E7", "E8")


def rankdata(values: np.ndarray) -> np.ndarray:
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


def spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    rx = rankdata(x)
    ry = rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def patched_images(
    images: np.ndarray,
    transform,
    device,
    dtype=torch.bfloat16,
) -> torch.Tensor:
    values = []
    for image in images:
        values.append(
            transform_pixels(image, transform, dtype)
        )
    return torch.stack(values, dim=0).to(device)


def compress_mask(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask.any(axis=-1)
    return (
        cv2.resize(
            mask.astype(np.uint8),
            (16, 16),
            interpolation=cv2.INTER_AREA,
        )
        > 0.15
    )


def pool_masked_tokens(
    tokens: torch.Tensor,
    masks: torch.Tensor,
    fallback_tokens: torch.Tensor | None = None,
) -> torch.Tensor:
    # tokens: [B, 256, D], masks: [B, 16, 16].
    flat = masks.reshape(masks.size(0), -1).to(tokens.dtype)
    counts = flat.sum(dim=1)
    pooled = (tokens * flat[..., None]).sum(dim=1)
    fallback = (
        fallback_tokens
        if fallback_tokens is not None
        else tokens.mean(dim=1)
    )
    valid = counts > 0
    pooled = torch.where(valid[:, None], pooled / counts.clamp_min(1)[:, None], fallback)
    return pooled


def load_dinov2(device):
    model = timm.create_model(
        "vit_small_patch14_dinov2.lvd142m",
        pretrained=False,
        num_classes=0,
        img_size=224,
    )
    state = torch.load(
        DINOV2_WEIGHTS, map_location="cpu", weights_only=True
    )
    state.pop("mask_token", None)
    position = state["pos_embed"]
    cls = position[:, :1]
    grid = position[:, 1:].reshape(1, 37, 37, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(
        grid, size=(16, 16), mode="bicubic", align_corners=False
    ).permute(0, 2, 3, 1).reshape(1, 256, -1)
    state["pos_embed"] = torch.cat([cls, grid], dim=1)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


def encode_lewm_endpoints(
    model,
    endpoint_images: np.ndarray,
    goal_image: np.ndarray,
    endpoint_cube_masks: np.ndarray,
    goal_cube_mask: np.ndarray,
    transform,
    device,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cls_costs = []
    region_costs = []
    features = []
    goal_mask = torch.as_tensor(
        compress_mask(goal_cube_mask), device=device
    )[None]
    with torch.inference_mode():
        goal_image_t = patched_images(
            np.asarray([goal_image]), transform, device
        )
        goal_output = model.lewm.encoder(
            goal_image_t, interpolate_pos_encoding=True
        )
        goal_hidden = goal_output.last_hidden_state
        goal_cls = model.lewm.projector(goal_hidden[:, 0])
        goal_patches = goal_hidden[:, 1:]
        goal_region = pool_masked_tokens(goal_patches, goal_mask)
        for start in range(0, len(endpoint_images), batch_size):
            end = min(start + batch_size, len(endpoint_images))
            images = patched_images(
                endpoint_images[start:end], transform, device
            )
            output = model.lewm.encoder(
                images, interpolate_pos_encoding=True
            )
            hidden = output.last_hidden_state
            cls = model.lewm.projector(hidden[:, 0])
            patches = hidden[:, 1:]
            masks = torch.stack(
                [
                    torch.as_tensor(
                        compress_mask(mask), device=device
                    )
                    for mask in endpoint_cube_masks[start:end]
                ]
            )
            region = pool_masked_tokens(patches, masks)
            cls_costs.append(
                ((cls - goal_cls) ** 2).sum(dim=-1).float().cpu()
            )
            region_costs.append(
                ((region - goal_region) ** 2)
                .sum(dim=-1)
                .float()
                .cpu()
            )
            features.append(cls.float().cpu())
    return (
        torch.cat(cls_costs).numpy(),
        torch.cat(region_costs).numpy(),
        torch.cat(features).numpy(),
        np.asarray([]),
    )


def encode_dino_endpoints(
    dino,
    endpoint_images: np.ndarray,
    goal_image: np.ndarray,
    endpoint_cube_masks: np.ndarray,
    goal_cube_mask: np.ndarray,
    transform,
    device,
    batch_size: int = 16,
) -> np.ndarray:
    costs = []
    goal_mask = torch.as_tensor(
        compress_mask(goal_cube_mask), device=device
    )[None]
    with torch.inference_mode():
        goal_t = patched_images(
            np.asarray([goal_image]), transform, device, torch.float32
        )
        goal_hidden = dino.forward_features(goal_t)
        goal_region = pool_masked_tokens(
            goal_hidden[:, 1:].float(), goal_mask
        )
        for start in range(0, len(endpoint_images), batch_size):
            end = min(start + batch_size, len(endpoint_images))
            images = patched_images(
                endpoint_images[start:end],
                transform,
                device,
                torch.float32,
            )
            hidden = dino.forward_features(images)
            masks = torch.stack(
                [
                    torch.as_tensor(
                        compress_mask(mask), device=device
                    )
                    for mask in endpoint_cube_masks[start:end]
                ]
            )
            region = pool_masked_tokens(hidden[:, 1:].float(), masks)
            costs.append(
                ((region - goal_region) ** 2)
                .sum(dim=-1)
                .float()
                .cpu()
            )
    return torch.cat(costs).numpy()


def predicted_endpoints(
    model,
    pool_path: Path,
    replay_path: Path,
    scaler: FixedScaler,
    transform,
    device,
    batch_size: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    with np.load(replay_path, allow_pickle=False) as replay:
        current = np.asarray(replay["prefix_image"], dtype=np.uint8)
        goal = np.asarray(replay["goal_image"], dtype=np.uint8)
    with np.load(pool_path, allow_pickle=True) as pool:
        actions = np.asarray(pool["actions"], dtype=np.float32)
    normalized = (
        (actions - scaler.mean) / scaler.std
    ).astype(np.float32).reshape(len(actions), 5, 25)
    current_t = transform_pixels(
        current, transform, torch.bfloat16
    )[None, None, None].to(device)
    goal_t = transform_pixels(
        goal, transform, torch.bfloat16
    )[None, None, None].to(device)
    action_t = torch.as_tensor(
        normalized[None], dtype=torch.bfloat16, device=device
    )
    costs = []
    embeddings = []
    with torch.inference_mode():
        group_ranges = [(0, min(300, len(actions)))]
        if len(actions) > 300:
            group_ranges.append((300, len(actions)))
        for group_start, group_end in group_ranges:
            group_costs = []
            group_embeddings = []
            for start in range(group_start, group_end, batch_size):
                end = min(start + batch_size, group_end)
                count = end - start
                info = {
                    "pixels": current_t.expand(1, count, 1, 3, 224, 224),
                    "goal": goal_t.expand(1, count, 1, 3, 224, 224),
                    "action": torch.zeros(
                        (1, count, 1, 25),
                        dtype=torch.bfloat16,
                        device=device,
                    ),
                }
                cost = model.lewm.get_cost(info, action_t[:, start:end])
                group_costs.append(cost.float().cpu())
                group_embeddings.append(
                    info["predicted_emb"][:, :, -1].float().cpu()
                )
            costs.append(torch.cat(group_costs, 1))
            embeddings.append(torch.cat(group_embeddings, 1))
    return torch.cat(costs, 1).numpy()[0], torch.cat(embeddings, 1).numpy()[0]


def fit_ridge(
    features: np.ndarray, targets: np.ndarray, alpha: float = 1.0
) -> dict:
    mean = features.mean(axis=0)
    std = np.maximum(features.std(axis=0), 1e-6)
    x = (features - mean) / std
    y_mean = float(targets.mean())
    y = targets - y_mean
    gram = x.T @ x + alpha * np.eye(x.shape[1])
    weights = np.linalg.solve(gram, x.T @ y)
    return {
        "mean": mean,
        "std": std,
        "weights": weights,
        "y_mean": y_mean,
        "alpha": alpha,
    }


def apply_ridge(readout: dict, features: np.ndarray) -> np.ndarray:
    x = (features - readout["mean"]) / readout["std"]
    return x @ readout["weights"] + readout["y_mean"]


def ranking_metrics(
    score: np.ndarray,
    success: np.ndarray,
    task_distance: np.ndarray,
) -> dict:
    order = np.argsort(score, kind="stable")
    selected = int(order[0])
    successful = np.flatnonzero(success)
    best_rank = None
    if len(successful):
        best = successful[np.argmin(score[successful])]
        best_rank = int(1 + np.sum(score < score[best]))
    return {
        "selected_index": selected,
        "selected_success": bool(success[selected]),
        "best_success_rank": best_rank,
        "success_regret": (
            None
            if not len(successful)
            else int(bool(success[selected]) != bool(success[best]))
        ),
        "task_distance_regret": float(
            task_distance[selected] - task_distance.min()
        ),
        "top1": int(success[order[0]]),
        "top5": int(success[order[:5]].any()),
        "top10": int(success[order[:10]].any()),
        "top20": int(success[order[:20]].any()),
        "top50": int(success[order[:50]].any()),
        "spearman_task_distance": spearman(score, task_distance),
    }


def random_metrics(
    success: np.ndarray,
    task_distance: np.ndarray,
    seed: int,
    repeats: int = 200,
) -> dict:
    rng = np.random.default_rng(seed)
    records = []
    for _ in range(repeats):
        score = rng.permutation(len(success))
        records.append(ranking_metrics(score, success, task_distance))
    return {
        "selected_index": -1,
        "selected_success": float(
            np.mean([row["selected_success"] for row in records])
        ),
        "best_success_rank": float(
            np.mean(
                [
                    row["best_success_rank"]
                    for row in records
                    if row["best_success_rank"] is not None
                ]
            )
        )
        if any(row["best_success_rank"] is not None for row in records)
        else None,
        "success_regret": float(
            np.mean([row["success_regret"] for row in records])
        )
        if any(row["success_regret"] is not None for row in records)
        else None,
        "task_distance_regret": float(
            np.mean([row["task_distance_regret"] for row in records])
        ),
        "top1": float(np.mean([row["top1"] for row in records])),
        "top5": float(np.mean([row["top5"] for row in records])),
        "top10": float(np.mean([row["top10"] for row in records])),
        "top20": float(np.mean([row["top20"] for row in records])),
        "top50": float(np.mean([row["top50"] for row in records])),
        "spearman_task_distance": None,
    }


def clopper_pearson(successes: int, total: int, alpha: float = 0.05):
    low = 0.0 if successes == 0 else beta.ppf(
        alpha / 2, successes, total - successes + 1
    )
    high = 1.0 if successes == total else beta.ppf(
        1 - alpha / 2, successes + 1, total - successes
    )
    return float(low), float(high)


def sign_flip_p(values: np.ndarray, repeats: int = 200_000, seed: int = 1):
    values = np.asarray(values, dtype=np.float64)
    observed = float(values.mean())
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(repeats):
        sampled = float((values * rng.choice([-1, 1], size=len(values))).mean())
        count += abs(sampled) >= abs(observed) - 1e-15
    return observed, float((count + 1) / (repeats + 1))


def parent_bootstrap_ci(values: list[float], seed: int, repeats: int = 10000):
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 0 or float(array.std()) == 0.0:
        return None
    rng = np.random.default_rng(seed)
    samples = rng.choice(array, size=(repeats, len(array)), replace=True).mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def load_readout(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {
            key: np.asarray(data[key])
            for key in ("mean", "std", "weights", "y_mean", "alpha")
        }


def save_readout(path: Path, readout: dict) -> None:
    with guarded_write(path).open("wb") as handle:
        np.savez_compressed(handle, **readout)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=("development", "confirmation"), required=True
    )
    parser.add_argument("--parent-manifest", default=None)
    parser.add_argument("--pool-root", default=None)
    parser.add_argument("--replay-root", default=None)
    parser.add_argument("--output-root", default=None)
    args = parser.parse_args()
    parent_manifest_path = (
        Path(args.parent_manifest)
        if args.parent_manifest
        else RUN_ROOT / "parents_v2/parent_manifest_v2.json"
    )
    parent_manifest = json.loads(
        parent_manifest_path.read_text(encoding="utf-8")
    )
    parents = [
        row
        for row in parent_manifest["parents"]
        if row["split"] == args.split
    ]
    pool_root = (
        Path(args.pool_root)
        if args.pool_root
        else RUN_ROOT / f"candidate_pools_v1/{args.split}"
    )
    replay_root = (
        Path(args.replay_root)
        if args.replay_root
        else RUN_ROOT / f"candidate_replay_v2/{args.split}"
    )
    output_root = ensure_dir(
        Path(args.output_root)
        if args.output_root
        else RUN_ROOT / f"candidate_scores_v1/{args.split}"
    )
    readout_path = RUN_ROOT / "candidate_scores_v1/development/readout_v1.npz"
    if args.split == "confirmation" and not readout_path.exists():
        raise RuntimeError("Development readout must be frozen first")
    direct_map = {
        (int(row["task_id"]), int(row["episode_id"])): row
        for row in (
            json.loads(line)
            for line in (RUN_ROOT / "direct_bank_v2/episodes.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        )
    }
    action_stats = compute_action_stats(DATASET)
    scaler = FixedScaler(action_stats["mean"], action_stats["std"])
    transform = image_transform(224, torch.bfloat16)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = make_model(
        LEWM_POLICY,
        device,
        generator=None,
        generator_stats={},
        prior=None,
        prior_stats={},
        lowdim_keys=[],
    )
    dino = load_dinov2(device)

    parent_records = []
    all_features = []
    all_targets = []
    all_feature_parents = []
    for parent in parents:
        parent_key = parent["parent_key"]
        pool_path = pool_root / f"{parent_key}.npz"
        replay_path = replay_root / f"{parent_key}.npz"
        if not pool_path.exists() or not replay_path.exists():
            raise FileNotFoundError((pool_path, replay_path))
        with np.load(pool_path, allow_pickle=True) as pool:
            source = np.asarray(pool["source"], dtype=str)
            pool_cost = np.asarray(pool["predicted_cost"], dtype=np.float64)
            actions = np.asarray(pool["actions"], dtype=np.float32)
        with np.load(replay_path, allow_pickle=False) as replay:
            ever_success = np.asarray(replay["ever_success"], dtype=bool)
            fixed25_success = np.asarray(
                replay["fixed25_success"], dtype=bool
            )
            first_success = np.asarray(
                replay["first_success_step"], dtype=np.int16
            )
            endpoint_images = np.asarray(
                replay["endpoint_pixels"], dtype=np.uint8
            )
            endpoint_state = np.asarray(
                replay["endpoint_state"], dtype=np.float32
            )
            endpoint_cube_mask = np.asarray(
                replay["endpoint_cube_mask"], dtype=bool
            )
            goal_cube_mask = np.asarray(
                replay["goal_cube_mask"], dtype=bool
            )
            goal_state = np.asarray(
                direct_map[
                    (int(parent["task_id"]), int(parent["episode_id"]))
                ]["goal_state"],
                dtype=np.float32,
            )
            task_distance = np.asarray(
                replay["max_object_target_distance"], dtype=np.float64
            )
            object_positions = np.asarray(
                replay["object_positions"], dtype=np.float64
            )
            target_positions = np.asarray(
                replay["target_positions"], dtype=np.float64
            )
            goal_image = np.asarray(replay["goal_image"], dtype=np.uint8)
        e1_cost, predicted_emb = predicted_endpoints(
            model,
            pool_path,
            replay_path,
            scaler,
            transform,
            device,
        )
        generation_delta = np.abs(e1_cost - pool_cost)
        e2_cost, e3_cost, e2_features, _ = encode_lewm_endpoints(
            model,
            endpoint_images,
            goal_image,
            endpoint_cube_mask,
            goal_cube_mask,
            transform,
            device,
        )
        e4_cost = encode_dino_endpoints(
            dino,
            endpoint_images,
            goal_image,
            endpoint_cube_mask,
            goal_cube_mask,
            transform,
            device,
        )
        e6_cost = np.linalg.norm(
            object_positions - target_positions, axis=2
        ).sum(axis=1)
        e7_cost = np.linalg.norm(
            endpoint_state - goal_state[None], axis=1
        )
        e8_cost = task_distance
        all_features.append(e2_features)
        all_targets.append(task_distance)
        all_feature_parents.extend([parent_key] * len(task_distance))
        parent_records.append(
            {
                "parent_key": parent_key,
                "source": source,
                "actions": actions,
                "ever_success": ever_success,
                "fixed25_success": fixed25_success,
                "first_success_step": first_success,
                "task_distance": task_distance,
                "E1": e1_cost,
                "E1_generation_reported": pool_cost,
                "E1_rescore_abs_delta": generation_delta,
                "E2": e2_cost,
                "E3": e3_cost,
                "E4": e4_cost,
                "E6": e6_cost,
                "E7": e7_cost,
                "E8": e8_cost,
                "e2_features": e2_features,
                "predicted_features": predicted_emb,
            }
        )
        print(
            json.dumps(
                {
                    "parent": parent_key,
                    "candidates": len(actions),
                    "ever_success": int(ever_success.sum()),
                    "e1_rescore_max_abs_delta": float(
                        generation_delta.max()
                    ),
                    "e1_rescore_mean_abs_delta": float(
                        generation_delta.mean()
                    ),
                }
            ),
            flush=True,
        )

    X = np.concatenate(all_features, axis=0)
    y = np.concatenate(all_targets, axis=0)
    groups = np.asarray(all_feature_parents)
    if args.split == "development":
        folds = np.asarray(
            [
                int(
                    __import__("hashlib")
                    .sha256(group.encode("utf-8"))
                    .hexdigest()[:8],
                    16,
                )
                % 5
                for group in groups
            ]
        )
        for record in parent_records:
            parent_fold = int(
                __import__("hashlib")
                .sha256(record["parent_key"].encode("utf-8"))
                .hexdigest()[:8],
                16,
            ) % 5
            train = folds != parent_fold
            readout = fit_ridge(X[train], y[train], alpha=1.0)
            record["E5_true"] = apply_ridge(
                readout, record["e2_features"]
            )
            record["E5_pred"] = apply_ridge(
                readout, record["predicted_features"]
            )
        final_readout = fit_ridge(X, y, alpha=1.0)
        save_readout(readout_path, final_readout)
    else:
        readout = load_readout(readout_path)
        for record in parent_records:
            record["E5_true"] = apply_ridge(
                readout, record["e2_features"]
            )
            record["E5_pred"] = apply_ridge(
                readout, record["predicted_features"]
            )

    candidate_rows = []
    per_parent_rows = []
    for record in parent_records:
        parent_key = record["parent_key"]
        for label_name, success in (
            ("ever_success", record["ever_success"]),
            ("fixed25_success", record["fixed25_success"]),
        ):
            for evaluator in EVALUATORS:
                metrics = ranking_metrics(
                    record[evaluator], success, record["task_distance"]
                )
                natural = record["source"] == "natural_cem_final_round"
                natural_metrics = None
                if natural.any():
                    natural_metrics = ranking_metrics(
                        record[evaluator][natural],
                        success[natural],
                        record["task_distance"][natural],
                    )
                per_parent_rows.append(
                    {
                        "parent_key": parent_key,
                        "label": label_name,
                        "evaluator": evaluator,
                        **metrics,
                        "natural_selected_success": (
                            natural_metrics["selected_success"]
                            if natural_metrics
                            else None
                        ),
                        "natural_best_success_rank": (
                            natural_metrics["best_success_rank"]
                            if natural_metrics
                            else None
                        ),
                        "natural_successful_candidates": int(
                            success[natural].sum() if natural.any() else 0
                        ),
                    }
                )
            random_row = random_metrics(
                success,
                record["task_distance"],
                int(
                    __import__("hashlib")
                    .sha256(
                        f"{parent_key}|{label_name}".encode("utf-8")
                    )
                    .hexdigest()[:8],
                    16,
                ),
            )
            per_parent_rows.append(
                {
                    "parent_key": parent_key,
                    "label": label_name,
                    "evaluator": "E9",
                    **random_row,
                    "natural_selected_success": None,
                    "natural_best_success_rank": None,
                    "natural_successful_candidates": None,
                }
            )
        for index in range(len(record["actions"])):
            row = {
                "parent_key": parent_key,
                "candidate_index": index,
                "source": str(record["source"][index]),
                "ever_success": bool(record["ever_success"][index]),
                "fixed25_success": bool(record["fixed25_success"][index]),
                "first_success_step": int(
                    record["first_success_step"][index]
                ),
                "task_distance": float(record["task_distance"][index]),
                "E1_generation_reported": float(
                    record["E1_generation_reported"][index]
                ),
                "E1_rescore_abs_delta": float(
                    record["E1_rescore_abs_delta"][index]
                ),
            }
            for evaluator in EVALUATORS:
                row[evaluator] = float(record[evaluator][index])
            candidate_rows.append(row)
        score_path = output_root / f"{parent_key}.npz"
        with guarded_write(score_path).open("wb") as handle:
            np.savez_compressed(
                handle,
                source=record["source"],
                ever_success=record["ever_success"],
                fixed25_success=record["fixed25_success"],
                first_success_step=record["first_success_step"],
                task_distance=record["task_distance"],
                **{name: record[name] for name in EVALUATORS},
                E1_generation_reported=record["E1_generation_reported"],
                E1_rescore_abs_delta=record["E1_rescore_abs_delta"],
                e2_features=record["e2_features"],
                predicted_features=record["predicted_features"],
            )

    with guarded_write(output_root / "per_parent_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_parent_rows[0]))
        writer.writeheader()
        writer.writerows(per_parent_rows)
    with guarded_write(output_root / "per_candidate_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(candidate_rows[0]))
        writer.writeheader()
        writer.writerows(candidate_rows)

    aggregate = []
    for label_name in ("ever_success", "fixed25_success"):
        for evaluator in (*EVALUATORS, "E9"):
            selected = [
                row
                for row in per_parent_rows
                if row["label"] == label_name
                and row["evaluator"] == evaluator
            ]
            top1_value = float(np.sum([row["top1"] for row in selected]))
            if evaluator == "E9":
                top1_rate = top1_value / len(selected)
                low = high = None
            else:
                top1_rate = top1_value / len(selected)
                low, high = clopper_pearson(
                    int(top1_value), len(selected)
                )
            aggregate.append(
                {
                    "label": label_name,
                    "evaluator": evaluator,
                    "parents": len(selected),
                    "top1_successes": top1_value,
                    "top1_rate": top1_rate,
                    "top1_exact_ci_low": low,
                    "top1_exact_ci_high": high,
                    "top5_rate": float(
                        np.mean([row["top5"] for row in selected])
                    ),
                    "top10_rate": float(
                        np.mean([row["top10"] for row in selected])
                    ),
                    "mean_best_success_rank": float(
                        np.mean(
                            [
                                row["best_success_rank"]
                                for row in selected
                                if row["best_success_rank"] is not None
                            ]
                        )
                    )
                    if any(
                        row["best_success_rank"] is not None
                        for row in selected
                    )
                    else None,
                    "mean_task_distance_regret": float(
                        np.mean(
                            [row["task_distance_regret"] for row in selected]
                        )
                    ),
                    "spearman_defined_parents": sum(
                        row["spearman_task_distance"] is not None
                        for row in selected
                    ),
                    "mean_spearman": float(
                        np.mean(
                            [
                                row["spearman_task_distance"]
                                for row in selected
                                if row["spearman_task_distance"] is not None
                            ]
                        )
                    )
                    if any(
                        row["spearman_task_distance"] is not None
                        for row in selected
                    )
                    else None,
                }
            )
    with guarded_write(output_root / "evaluator_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate[0]))
        writer.writeheader()
        writer.writerows(aggregate)

    paired = {}
    for label_name in ("ever_success", "fixed25_success"):
        mapping = defaultdict(dict)
        for row in per_parent_rows:
            if row["label"] == label_name:
                mapping[row["parent_key"]][row["evaluator"]] = row
        for other in ("E2", "E3", "E4", "E5_true", "E5_pred", "E6", "E7", "E8", "E9"):
            differences = np.asarray(
                [
                    values[other]["top1"] - values["E1"]["top1"]
                    for values in mapping.values()
                ],
                dtype=np.float64,
            )
            mean, pvalue = sign_flip_p(differences)
            paired[f"{other}_minus_E1_{label_name}"] = {
                "mean_difference": mean,
                "sign_flip_p": pvalue,
                "bootstrap_cluster_ci": parent_bootstrap_ci(
                    list(differences), 20261213
                ),
                "fixed": int(np.sum(differences > 0)),
                "broken": int(np.sum(differences < 0)),
                "tie": int(np.sum(differences == 0)),
            }
    write_json(output_root / "paired_comparisons.json", paired)
    summary = {
        "status": "completed",
        "split": args.split,
        "parents": len(parent_records),
        "candidates": len(candidate_rows),
        "evaluators": list(EVALUATORS),
        "readout_used": str(readout_path)
        if args.split == "development"
        else str(readout_path),
        "source_counts": dict(
            Counter(row["source"] for row in candidate_rows)
        ),
        "E1_generation_vs_rescore": {
            "max_abs_delta": float(
                max(
                    float(record["E1_rescore_abs_delta"].max())
                    for record in parent_records
                )
            ),
            "mean_abs_delta": float(
                np.mean(
                    [
                        float(record["E1_rescore_abs_delta"].mean())
                        for record in parent_records
                    ]
                )
            ),
        },
        "paired_comparisons": paired,
        "raw_per_parent_directory": str(output_root),
    }
    write_json(output_root / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "paired_comparisons"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
