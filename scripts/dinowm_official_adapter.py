"""CPU-only adapter to the official DINO-WM PushT weights released in facebook/jepa-wms
(`dino_wm_pusht`), loaded through the repo's own hubconf loader (no vendor changes).

Native cost (CONFIG): mean patch-token MSE + 0.1 x mean proprio-embedding MSE at the
last step. The goal is encoded with its proprio, which is privileged information.
History is one frame, growing to the wrapper's native ctxt_window=2.
"""

import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from dinowm_model_adapter import file_sha

CONFIG = "configs/evals/simu_env_planning/pt/dino-wm/pt_L2_cem_sourcedset_H6_nas6_ctxt2_r224_alpha0.1_ep96_decode.yaml"


class OfficialDinoWMAdapter:
    def __init__(self, source, run_dir, torch_hub_dir, checkpoint, workdir, threads=4):
        import torch
        import yaml

        torch.set_num_threads(threads)
        torch.manual_seed(42)
        torch.hub.set_dir(str(Path(torch_hub_dir).resolve()))
        source = Path(source).resolve()
        sys.path.insert(0, str(source))
        cfg = yaml.safe_load((source / CONFIG).read_text())
        objective = cfg["planner"]["planning_objective"]
        assert (
            objective["objective_type"] == "L2"
            and not objective["sum_all_diffs"]
            and cfg["model_kwargs"]["wrapper_kwargs"]["ctxt_window"] == 2
        )
        # Decoder heads only render predictions; the planning cost does not use them, and their configured paths do not exist here.
        del cfg["model_kwargs"]["pretrain_kwargs"]["heads_cfg"]
        cfg["folder"] = str(Path(run_dir).resolve())
        cfg["model_kwargs"]["checkpoint"] = checkpoint
        patched = Path(workdir) / "dino_wm_pusht_eval.yaml"
        patched.write_text(yaml.safe_dump(cfg))
        # hubconf imports init_module from evals/simu_env_planning/eval.py, whose module-level imports need every simulator
        # (gym, metaworld, d4rl). That init_module only forwards to the model module's init_module (eval.py:310-336).
        import importlib
        import types

        shim = types.ModuleType("evals.simu_env_planning.eval")
        shim.init_module = lambda module_name, **kw: importlib.import_module(module_name).init_module(**kw)
        sys.modules["evals.simu_env_planning.eval"] = shim
        import hubconf
        from evals.simu_env_planning.planning.planning.objectives import ReprTargetDistMPCObjective

        self.wm, self.pre = hubconf._load_model_with_config(
            str(patched), "dino_wm_pusht", device="cpu", pretrained=False
        )
        self.wm.eval().requires_grad_(False)
        self.torch = torch
        self.alpha = objective["alpha"]
        self.objective = ReprTargetDistMPCObjective
        hub = Path(torch_hub_dir)
        self.provenance = dict(
            checkpoint_sha256=file_sha(Path(run_dir) / checkpoint),
            config=CONFIG,
            config_sha256=file_sha(source / CONFIG),
            patched_config_sha256=file_sha(patched),
            encoder_sha256=file_sha(hub / "checkpoints/dinov2_vits14_pretrain.pth"),
            frameskip=5,
            history_limit=self.wm.ctxt_window,
            initial_history=1,
            proprio="agent position + velocity (SWM state[[0,1,5,6]]) as input; goal proprio used by the cost: PRIVILEGED",
            goal_cost=f"mean patch-token MSE + {self.alpha} x mean proprio-embedding MSE, last step (native ReprTargetDistMPCObjective)",
            note="P is native EncPredWM.unroll incl. predicted proprio; T supplies real visual and proprio history; E encodes real frames with real proprio",
            removed_config_keys=["model_kwargs.pretrain_kwargs.heads_cfg (decoder heads, unused by the cost)"],
        )

    def encode(self, pixels, proprio):
        from tensordict import TensorDict

        t = self.torch
        z = self.wm.encode(
            TensorDict(
                {
                    "visual": t.as_tensor(pixels).permute(0, 3, 1, 2)[:, None],
                    "proprio": t.as_tensor(proprio, dtype=t.float32)[:, None],
                }
            )
        )
        return z["visual"][:, 0], z["proprio"][:, 0]

    def cost(self, visual, proprio, goal_visual, goal_proprio):
        def dims(x):
            return tuple(range(2, x.ndim))

        return (visual - goal_visual).square().mean(dims(visual)) + self.alpha * (proprio - goal_proprio).square().mean(
            dims(proprio)
        )

    def witness_cost(self, w, k):
        import numpy as np

        return (
            np.square(w[k + "_visual"] - w["goal_visual"]).mean()
            + self.alpha * np.square(w[k + "_proprio"] - w["goal_proprio"]).mean()
        )

    def score(
        self,
        initial_pixels,
        initial_proprio,
        goal_pixels,
        goal_proprio,
        future_pixels,
        future_proprio,
        raw_actions,
        native_check=False,
    ):
        import numpy as np
        from tensordict import TensorDict

        t = self.torch
        n = len(raw_actions)
        window = self.wm.ctxt_window
        assert raw_actions.shape[1] == 25 and future_pixels.shape[:2] == (n, 5) and future_proprio.shape == (n, 5, 4)
        with t.inference_mode():
            iv, ip = self.encode(initial_pixels[None], initial_proprio[None])
            gv, gp = self.encode(goal_pixels[None], goal_proprio[None])
            ev, ep = self.encode(future_pixels.reshape(-1, *future_pixels.shape[2:]), future_proprio.reshape(-1, 4))
            ev = ev.reshape(n, 5, *ev.shape[1:])
            ep = ep.reshape(n, 5, *ep.shape[1:])
            actions = self.pre.normalize_actions(t.as_tensor(raw_actions, dtype=t.float32)).reshape(n, 5, -1)
            context = TensorDict({"visual": iv[:, None], "proprio": ip[:, None]})
            unrolled = self.wm.unroll(context, actions.transpose(0, 1))
            pv = unrolled["visual"][1:].transpose(0, 1)
            pp = unrolled["proprio"][1:].transpose(0, 1)
            # T: real visual and proprio history at every block; the model predicts only the last block.
            af = self.wm.model.encode_act(actions)
            hv = t.cat([iv[:, None].expand(n, 1, *iv.shape[1:]), ev[:, :4]], dim=1)
            hp = t.cat([ip[:, None].expand(n, 1, *ip.shape[1:]), ep[:, :4]], dim=1)
            tv, tp = [], []
            for h in range(5):
                lo = max(0, h + 1 - window)
                v, _, q = self.wm.model.forward_pred(hv[:, lo : h + 1], af[:, lo : h + 1], hp[:, lo : h + 1])
                tv.append(v[:, -1])
                tp.append(q[:, -1])
            tv = t.stack(tv, dim=1)
            tp = t.stack(tp, dim=1)
            t.testing.assert_close(pv[:, 0], tv[:, 0], rtol=0, atol=0)
            t.testing.assert_close(pp[:, 0], tp[:, 0], rtol=0, atol=0)
            features = {"P": (pv, pp), "T": (tv, tp), "E": (ev, ep)}
            scores = {k: self.cost(v, q, gv[:, None], gp[:, None]).float().numpy() for k, (v, q) in features.items()}
            assert all(np.isfinite(v).all() for v in scores.values())
            if native_check:
                goal = TensorDict({"visual": gv[None], "proprio": gp[None]})
                native = self.objective(None, target_enc=goal, sum_all_diffs=False, alpha=self.alpha)(
                    unrolled, actions.transpose(0, 1)
                ).numpy()
                np.testing.assert_allclose(scores["P"][:, -1], native, rtol=1e-5, atol=1e-6)

            def mse(v):
                return (v - ev).float().square().mean(tuple(range(2, v.ndim))).numpy()

            errors = {"P": mse(pv), "T": mse(tv), "static": mse(iv[:, None].expand_as(ev))}
            witness = {"goal_visual": gv[0].numpy(), "goal_proprio": gp[0].numpy()}
            for k, (v, q) in features.items():
                i = int(scores[k][:, -1].argmin())
                witness.update({k + "_visual": v[i, -1].numpy(), k + "_proprio": q[i, -1].numpy(), k + "_index": i})
            return scores, errors, witness
