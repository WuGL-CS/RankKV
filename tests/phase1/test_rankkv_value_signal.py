import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.dynamic_policies import build_rankkv_value_signal


def test_l0_uses_mix_signal():
    surf = np.array([0.2, 0.5, 1.0], dtype=float)
    vnorm = np.array([1.0, 0.0, 0.5], dtype=float)
    v, mode = build_rankkv_value_signal(
        layer_idx=0, att_len=3, surf=surf, vnorm=vnorm, alpha_l0=0.7
    )
    expected = 0.7 * surf + 0.3 * vnorm
    assert mode == "mix_l0"
    assert np.allclose(v, expected)


def test_upper_layers_use_vnorm_only():
    surf = np.array([0.2, 0.5, 1.0], dtype=float)
    vnorm = np.array([1.0, 0.0, 0.5], dtype=float)
    v, mode = build_rankkv_value_signal(
        layer_idx=3, att_len=3, surf=surf, vnorm=vnorm, alpha_l0=0.7
    )
    assert mode == "vnorm_only"
    assert np.allclose(v, vnorm)
