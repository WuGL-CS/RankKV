import numpy as np

from rankkv.algorithm import _gini


def test_gini_order_and_scale():
    uniform = np.ones(4)
    imbalanced = np.array([1, 1, 1, 5])
    monopoly = np.array([0, 0, 0, 8])
    assert _gini(uniform) == 0.0
    assert _gini(uniform) < _gini(imbalanced) < _gini(monopoly)
    assert _gini(monopoly) == 0.75
    assert _gini(imbalanced) == _gini(10 * imbalanced[::-1])
