import importlib.util
from pathlib import Path
import unittest

try:
    import torch
except ImportError:
    torch=None
base=Path(__file__).resolve()
source=base.parent/'probe_cube_teacher_forcing.py'
if not source.exists():source=base.parents[1]/'scripts/probe_cube_teacher_forcing.py'
spec=importlib.util.spec_from_file_location('teacher',source)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


@unittest.skipIf(torch is None,'torch required; run in the CPU model environment')
class TeacherTests(unittest.TestCase):
    def test_real_context_replaces_generated_history_without_future_leak(self):
        class Model:
            action_encoder=staticmethod(lambda a:a)
            def predict(self,z,a):return z+a
        init=torch.tensor([[1.]])
        actual=torch.tensor([[[10.],[20.],[30.]]])
        action=torch.tensor([[[2.],[3.],[4.]]])
        free=m.forecast(Model(),init,actual,action,3,False)
        forced=m.forecast(Model(),init,actual,action,3,True)
        torch.testing.assert_close(free,torch.tensor([[[3.],[6.],[10.]]]))
        torch.testing.assert_close(forced,torch.tensor([[[3.],[13.],[24.]]]))

    def test_history_window_and_leaving_action_alignment(self):
        class Model:
            action_encoder=staticmethod(lambda a:a)
            def predict(self,z,a):
                self.windows.append((z.clone(),a.clone()))
                return z+a
            def __init__(self):self.windows=[]
        model=Model()
        m.forecast(model,torch.tensor([[1.]]),torch.tensor([[[10.],[20.],[30.],[40.]]]),
                   torch.tensor([[[2.],[3.],[4.],[5.]]]),2,True)
        z,a=model.windows[-1]
        torch.testing.assert_close(z,torch.tensor([[[20.],[30.]]]))
        torch.testing.assert_close(a,torch.tensor([[[4.],[5.]]]))


if __name__=='__main__':unittest.main()
