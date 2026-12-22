"""Run point-lewm's `python -m dinowm_swm.train` unchanged, except that upstream
Trainer.val runs under torch.no_grad(). Run with cwd = the point-lewm checkout.

Upstream validation (third_party/dino_wm/train.py:555-) calls the model outside
no_grad. With model.train_encoder=true that keeps a full DINOv2 graph per batch and
runs out of memory at batch 128; validation never calls backward, so no weight or
logged loss changes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import dinowm_swm.train as entry
import torch
from dinowm_swm import add_upstream_to_path

add_upstream_to_path()
import train as upstream  # noqa: E402  third_party/dino_wm/train.py; entry.main() imports this same module

validate = upstream.Trainer.val
upstream.Trainer.val = lambda self: torch.no_grad()(validate)(self)
entry.main()
