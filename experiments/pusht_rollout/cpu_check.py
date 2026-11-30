"""Check the container and bundled model component without allocating a GPU."""
import torch
from module import SIGReg

torch.manual_seed(3072)
x = torch.randn(4, 8, 192, requires_grad=True, device="cpu")
loss = SIGReg()(x)
loss.backward()
assert torch.isfinite(loss) and torch.isfinite(x.grad).all() and x.grad.norm() > 0
print("CPU gradient check passed", torch.__version__)
