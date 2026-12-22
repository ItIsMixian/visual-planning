"""CPU-only adapter to fafraob/point-lewm's DINO-WM wrapper (no vendor changes).

A 25-step raw action sequence becomes five 5-action blocks z-scored by the
checkpoint's swm_h5_norm_stats.json. Initial history is one frame, growing to
num_hist=3. Cost is the native objective: patch-token MSE of each predicted
frame to the goal frame, mean over patches x dims. Proprio input is all zero
(the released noprop arm), so no goal proprio is used. The encoder is the
checkpoint's own when it saved one (model.train_encoder=true), else pretrained DINOv2.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class DinoWMAdapter:
    def __init__(self, source, run_dir, torch_hub_dir, checkpoint="model_latest.pth", threads=4, chunk=62):
        import torch

        torch.set_num_threads(threads)
        torch.manual_seed(42)
        torch.hub.set_dir(str(Path(torch_hub_dir).resolve()))
        sys.path.insert(0, str(Path(source).resolve()))
        # A saved encoder is pickled as hub-repo module `dinov2.*`; the loader unpickles before torch.hub puts it on the path.
        sys.path.insert(0, str(Path(torch_hub_dir).resolve() / "facebookresearch_dinov2_main"))
        from dinowm_swm.planning import load_dinowm_cost_model

        self.torch = torch
        run_dir = Path(run_dir)
        self.native = load_dinowm_cost_model(run_dir, checkpoint, device="cpu", chunk=chunk)
        self.native.eval().requires_grad_(False)
        self.wm = self.native.wm
        cfg = self.native.cfg
        # The loader always builds a fresh frozen DINOv2 (point-lewm dinowm_swm/planning.py:172).
        saved = torch.load(run_dir / "checkpoints" / checkpoint, map_location="cpu", weights_only=False).get("encoder")
        if saved is not None:
            self.wm.encoder.load_state_dict(saved.state_dict())
        assert cfg.num_hist == 3 and cfg.frameskip == 5 and cfg.concat_dim == 1 and self.native.proprio_in == 1
        stats = json.loads((run_dir / "swm_h5_norm_stats.json").read_text())
        self.mean = torch.tensor(stats["action_mean"], dtype=torch.float32)
        self.std = torch.tensor(stats["action_std"], dtype=torch.float32)
        hub = Path(torch_hub_dir)
        self.provenance = dict(
            checkpoint_sha256=file_sha(run_dir / "checkpoints" / checkpoint),
            hydra_sha256=file_sha(run_dir / "hydra.yaml"),
            norm_stats_sha256=file_sha(run_dir / "swm_h5_norm_stats.json"),
            encoder_sha256=file_sha(hub / "checkpoints/dinov2_vits14_pretrain.pth"),
            encoder_from_checkpoint=saved is not None,
            frameskip=5,
            history_limit=3,
            initial_history=1,
            proprio="zero input (noprop arm); goal proprio unused",
            precision="fp32 (hydra mixed_precision=bf16 autocasts only on CUDA)",
            goal_cost="patch-token MSE mean over patches x dims, native DinoWMCostModel objective",
            note="P is upstream VWorldModel rollout incl. predicted proprio channels; T and E encode real frames with zero proprio",
        )

    def pixels(self, frames):
        """(N,H,W,3) uint8 -> (N,3,224,224) with the wrapper's own transform."""
        return self.torch.stack([self.native.img_transform(x) for x in frames])

    def encode(self, frames):
        return self.native.encode_visual(self.pixels(frames)[:, None])[:, 0]

    def assemble(self, visual, act_emb):
        n, t = visual.shape[:2]
        prop = self.wm.encode_proprio(self.native._zeros_proprio(n, 1)).expand(n, t, -1)
        return self.native._assemble(visual, prop, act_emb)

    def witness_cost(self, w, k):
        import numpy as np

        return np.square(w[k] - w["goal"]).mean()

    def score(self, initial_pixels, goal_pixels, future_pixels, raw_actions, native_check=False):
        import numpy as np

        t = self.torch
        n = len(raw_actions)
        d = self.native.visual_dim
        assert raw_actions.shape[1] == 25 and future_pixels.shape[:2] == (n, 5)
        with t.inference_mode():
            initial, goal = self.encode(np.stack([initial_pixels, goal_pixels]))
            ev = self.encode(future_pixels.reshape(-1, *future_pixels.shape[2:])).reshape(n, 5, *initial.shape)
            actions = ((t.as_tensor(raw_actions, dtype=t.float32) - self.mean) / self.std).reshape(n, 5, -1)
            act = self.wm.encode_act(actions)
            # P: upstream VWorldModel.rollout, keeping every predicted frame.
            z = self.assemble(initial[None, None].expand(n, 1, -1, -1), act[:, :1])
            p = []
            for h in range(5):
                new = self.wm.predict(z[:, -3:])[:, -1:]
                p.append(new[:, 0, :, :d])
                if h < 4:
                    z = t.cat(
                        [
                            z,
                            t.cat(
                                [
                                    new[..., : -self.wm.action_dim],
                                    self.native._tile(act[:, h + 1 : h + 2], z.shape[2], self.wm.num_action_repeat),
                                ],
                                dim=3,
                            ),
                        ],
                        dim=1,
                    )
            p = t.stack(p, dim=1)
            # T: real history at every block, model predicts only the last block.
            real = self.assemble(t.cat([initial[None, None].expand(n, 1, -1, -1), ev[:, :4]], dim=1), act)
            teachers = []
            for h in range(5):
                lo = max(0, h + 1 - 3)
                teachers.append(self.wm.predict(real[:, lo : h + 1])[:, -1, :, :d])
            teacher = t.stack(teachers, dim=1)
            t.testing.assert_close(p[:, 0], teacher[:, 0], rtol=0, atol=0)
            features = {"P": p, "T": teacher, "E": ev}
            scores = {k: (v - goal).float().square().mean((2, 3)).numpy() for k, v in features.items()}
            assert all(np.isfinite(v).all() for v in scores.values())
            if native_check:
                x = self.pixels(initial_pixels[None])
                g = self.pixels(goal_pixels[None])
                info = {
                    "pixels": x[None, None].expand(1, n, 1, *x.shape[1:]),
                    "goal": g[None, None].expand(1, n, 1, *g.shape[1:]),
                }
                native = self.native.get_cost(info, actions[None])[0].numpy()
                np.testing.assert_allclose(scores["P"][:, -1], native, rtol=1e-5, atol=1e-6)
            errors = {k: (v - ev).float().square().mean((2, 3)).numpy() for k, v in features.items() if k != "E"}
            errors["static"] = (initial - ev).float().square().mean((2, 3)).numpy()
            witness = {"goal": goal.numpy()}
            for k, v in features.items():
                i = int(scores[k][:, -1].argmin())
                witness[k] = v[i, -1].numpy()
                witness[k + "_index"] = i
            return scores, errors, witness
