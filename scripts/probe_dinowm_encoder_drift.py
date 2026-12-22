"""Encoder drift and collapse check for a DINO-WM training checkpoint, CPU only.

Encodes fixed Cube held-out frames (initial + goal of the first N release scenes,
never in the training .h5) with the pretrained DINOv2 and with the checkpoint's
trained encoder, and compares the patch tokens.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from dinowm_model_adapter import DinoWMAdapter, file_sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["source", "run-dir", "torch-hub-dir", "checkpoint", "cohort", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--scenes", type=int, default=32)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    assert not a.output.exists()
    import torch

    model = DinoWMAdapter(a.source, a.run_dir, a.torch_hub_dir, threads=a.threads)
    assert not model.provenance["encoder_from_checkpoint"], (
        "--run-dir checkpoint must not hold a trained encoder: the reference is pretrained DINOv2"
    )
    records = sorted(json.loads((a.cohort / "manifest.json").read_text())["scenes"], key=lambda r: r["scene"])[
        : a.scenes
    ]
    frames = []
    for r in records:
        with np.load(a.cohort / "scenes" / f"{r['scene']:06d}" / "source_window.npz", allow_pickle=False) as z:
            frames += [z["pixels"][0], z["pixels"][25]]
    frames = np.stack(frames)
    payload = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    with torch.inference_mode():
        reference = model.encode(frames).float()
        before = {k: v.detach().clone() for k, v in model.wm.encoder.state_dict().items()}
        if "encoder" in payload:
            model.wm.encoder.load_state_dict(payload["encoder"].state_dict())
        trained = model.encode(frames).float()
    after = model.wm.encoder.state_dict()

    def flat(x):
        return x.reshape(-1, x.shape[-1])

    ref, new = flat(reference), flat(trained)
    weight_change = float(
        torch.sqrt(sum(((after[k].float() - before[k].float()) ** 2).sum() for k in before))
        / torch.sqrt(sum((before[k].float() ** 2).sum() for k in before))
    )
    std_ratio = float((new.std(0) / ref.std(0).clamp_min(1e-8)).mean())

    def effective_rank(x):
        s = torch.linalg.svdvals(x - x.mean(0))
        q = s / s.sum()
        return float(torch.exp(-(q * torch.log(q.clamp_min(1e-12))).sum()))

    rank = dict(reference=effective_rank(ref), trained=effective_rank(new))
    rank_ratio = rank["trained"] / rank["reference"]
    result = dict(
        checkpoint=str(a.checkpoint),
        checkpoint_sha256=file_sha(a.checkpoint),
        has_trained_encoder="encoder" in payload,
        frames=len(frames),
        scenes=[r["scene"] for r in records],
        cohort=str(a.cohort),
        encoder_weight_relative_change=weight_change,
        token_cosine_mean=float(torch.nn.functional.cosine_similarity(ref, new, dim=-1).mean()),
        token_relative_l2=float((new - ref).norm() / ref.norm()),
        per_dim_std_ratio_mean=std_ratio,
        effective_rank=rank,
        effective_rank_ratio=rank_ratio,
        collapse=std_ratio < 0.5 or rank_ratio < 0.5,
        definitions=dict(
            per_dim_std_ratio_mean="mean over 384 dims of std(trained)/std(pretrained), std over frames x patches",
            collapse="fixed before training: per_dim_std_ratio_mean < 0.5 or effective_rank_ratio < 0.5",
            effective_rank="exp entropy of normalized singular values of centered tokens",
        ),
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ["scenes", "definitions"]}))


if __name__ == "__main__":
    main()
