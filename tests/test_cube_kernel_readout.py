import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from cube_kernel_readout import fit_map, transform
from cube_state_readout import ridge_family, predict


def test_kernel_recovers_nonlinear_variation_and_mapping_is_train_only():
    rng = np.random.default_rng(7)
    x = rng.uniform(-2, 2, (24, 12, 2))
    y = np.stack((x[..., 0]**2, x[..., 1]**2, x[..., 0]*x[..., 1]), -1)
    y -= y.mean(1, keepdims=True)
    mapping = fit_map(x[:18], 1, 64, 9)
    before = mapping[2].components_.copy()
    train, test = transform(x[:18], mapping), transform(x[18:], mapping)
    np.testing.assert_allclose(test.mean(1), 0, atol=1e-12)
    model = ridge_family(train.reshape(-1, 64), y[:18].reshape(-1, 3), [1e-5])[0]
    pred = predict(test, model)
    assert np.square(pred-y[18:]).mean() < .1 * np.square(y[18:]).mean()
    transform(x[18:]+100, mapping)
    np.testing.assert_array_equal(before, mapping[2].components_)


def test_additive_probe_preserves_centered_linear_features():
    rng=np.random.default_rng(19)
    x=rng.normal(size=(8,10,4))
    fitted=fit_map(x[:6],1,20,3)
    mapped=transform(x[6:],fitted,include_linear=True)
    raw=(x[6:]-fitted[0])/fitted[1]
    raw-=raw.mean(1,keepdims=True)
    np.testing.assert_allclose(mapped[...,:4],raw,atol=1e-14)
