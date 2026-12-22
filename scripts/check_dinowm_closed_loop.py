"""Small fixed-bank receding-horizon integration check for DINO-WM on PushT/TwoRoom
release scenes, CPU only: 16 frozen bank sequences re-scored at every replan; not CEM and not a success-rate benchmark."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from dinowm_model_adapter import DinoWMAdapter
from planar_replay import Replay, physical

CANDIDATES = list(range(0, 62, 4))


class Rows:
    """h5-column view of a 26-frame release window: source row r -> window index r-start."""

    def __init__(self, values, start):
        self.values, self.start = values, start

    def __getitem__(self, row):
        return self.values[row - self.start]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["source", "run-dir", "torch-hub-dir", "cohort", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--task", choices=["pusht", "tworoom"], required=True)
    p.add_argument("--weights", choices=["fafraob", "official"], default="fafraob")
    p.add_argument("--checkpoint", default="model_latest.pth")
    p.add_argument("--scenes", type=int, nargs="+", required=True)
    p.add_argument("--replans", type=int, default=3)
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    import torch

    if a.weights == "official":
        assert a.task == "pusht"
        from dinowm_official_adapter import OfficialDinoWMAdapter

        model = OfficialDinoWMAdapter(a.source, a.run_dir, a.torch_hub_dir, a.checkpoint, a.output, threads=a.threads)
    else:
        model = DinoWMAdapter(a.source, a.run_dir, a.torch_hub_dir, a.checkpoint, threads=a.threads)

    def cost(pixels, proprio, goal_pixels, goal_proprio, raw):
        """Native P cost at step 25 for raw (n,25,A) sequences planned from one observation."""
        n = len(raw)
        with torch.inference_mode():
            if a.weights == "official":
                from tensordict import TensorDict

                iv, ip = model.encode(pixels[None], proprio[None])
                gv, gp = model.encode(goal_pixels[None], goal_proprio[None])
                actions = model.pre.normalize_actions(torch.as_tensor(raw, dtype=torch.float32)).reshape(n, 5, -1)
                u = model.wm.unroll(
                    TensorDict({"visual": iv[:, None], "proprio": ip[:, None]}), actions.transpose(0, 1)
                )
                return model.cost(u["visual"][-1][:, None], u["proprio"][-1][:, None], gv[:, None], gp[:, None])[
                    :, 0
                ].numpy()
            x = model.pixels(pixels[None])
            g = model.pixels(goal_pixels[None])
            actions = ((torch.as_tensor(raw, dtype=torch.float32) - model.mean) / model.std).reshape(n, 5, -1)
            info = {
                "pixels": x[None, None].expand(1, n, 1, *x.shape[1:]),
                "goal": g[None, None].expand(1, n, 1, *g.shape[1:]),
            }
            return model.native.get_cost(info, actions[None])[0].numpy()

    key = "state" if a.task == "pusht" else "proprio"
    results = []
    for sid in a.scenes:
        d = a.cohort / "scenes" / f"{sid:06d}"
        row = json.loads((d / "source.json").read_text())["original_row"]
        with np.load(d / "source_window.npz") as z:
            window = {k: z[k].copy() for k in ["pixels", "proprio", key]}
        bank = np.load(d / "actions.npy")
        with np.load(d / "features.npz") as z:
            stored = z["states"].copy()
        with np.load(d / "replay_pixels.npz") as z:
            stored_pixels = z["pixels"][0].copy()
        replay = Replay(a.task, {key: Rows(window[key], row)})
        try:
            # Gate: the release-window reset must reproduce a stored candidate replay before the loop is trusted.
            _, states, pixels = replay.run(row, bank[0])
            gate = dict(
                max_state_diff=float(np.abs(states - stored[0]).max()),
                pixels_equal=bool(np.array_equal(pixels, stored_pixels)),
            )
            assert gate["max_state_diff"] <= 1e-6, gate
            replay.reset(row)
            current = window["pixels"][0]
            prop = window["proprio"][0]
            raw = bank[CANDIDATES]
            steps = []
            frames = [current]
            start = time.monotonic()
            for replan in range(a.replans):
                c = cost(current, prop, window["pixels"][25], window["proprio"][25], raw)
                assert c.shape == (16,) and np.isfinite(c).all()
                chosen = int(c.argmin())
                for action in raw[chosen, :5]:
                    replay.env.step(action)
                state = replay.state()
                current = np.asarray(replay.env.render()).copy()
                frames.append(current)
                prop = state[[0, 1, 5, 6]].astype(np.float32) if a.task == "pusht" else state
                steps.append(
                    dict(
                        replan=replan,
                        physical_step=5 * (replan + 1),
                        candidate=CANDIDATES[chosen],
                        cost=float(c[chosen]),
                        state=state.tolist(),
                        physical=physical(a.task, state, replay.goal),
                    )
                )
        finally:
            replay.env.close()
        np.savez_compressed(
            a.output / f"scene-{sid:06d}-frames.npz", pixels=np.stack(frames), goal=window["pixels"][25]
        )
        results.append(
            dict(
                scene=sid,
                row=row,
                reset_gate=gate,
                steps=steps,
                success_at_15=steps[-1]["physical"]["success"],
                ever_success=any(s["physical"]["success"] for s in steps),
                seconds=time.monotonic() - start,
            )
        )
        print("LOOP", sid, gate, results[-1]["success_at_15"], round(results[-1]["seconds"], 1), flush=True)
    (a.output / "result.json").write_text(
        json.dumps(
            dict(
                completed=True,
                task=a.task,
                weights=a.weights,
                candidates=CANDIDATES,
                replans=a.replans,
                model=model.provenance,
                results=results,
                scope="Integration evidence only: 16 frozen bank sequences re-scored at each replan, first 5 actions executed; "
                "not CEM, not a standard success-rate evaluation, not merged with fixed-bank diagnostic statistics.",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
