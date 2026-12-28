# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import pytest

import awkward as ak
from awkward._connect.lazy import lazy

data = [[1.0, 2.0], [], [3.0]]

expressions = {
    "one input": lambda a, b: a * 2 + 1,
    "scalar first": lambda a, b: 1 - a * 2,
    "two inputs": lambda a, b: a * 2 + b,
    "nested right": lambda a, b: a + (b * a - 1),
    "swapped": lambda a, b: (b + 1) * a,
}


@pytest.mark.parametrize("name", expressions)
def test_attrs_and_behavior(name):
    a = ak.Array(data, attrs={"run": 1, "a": "a"}, behavior={"key": 1})
    b = ak.Array(data, attrs={"run": 2, "b": "b"})
    expression = expressions[name]

    eager = expression(a, b)
    result = expression(lazy(a), lazy(b))
    fused = result.compute(fuse=True)

    assert result.executor.fused_hits["cpu"] == 1
    assert fused.to_list() == eager.to_list()
    assert dict(fused.attrs) == dict(eager.attrs)
    assert dict(result.compute(fuse=False).attrs) == dict(eager.attrs)
    assert fused.behavior == eager.behavior


def test_attrs_after_reduction():
    a = ak.Array(data, attrs={"run": 1})
    eager = ak.sum(a * 2 + 1, axis=-1)
    fused = (lazy(a) * 2 + 1).sum().compute(fuse=True)
    assert fused.to_list() == eager.to_list()
    assert dict(fused.attrs) == dict(eager.attrs)


def test_named_axis():
    a = ak.with_named_axis(ak.Array(data), ("x", "y"))
    b = ak.Array(data)
    fused = (lazy(a) * 2 + lazy(b)).compute(fuse=True)
    assert fused.named_axis == (a * 2 + b).named_axis == {"x": 0, "y": 1}


def test_named_axis_mismatch():
    a = ak.with_named_axis(ak.Array(data), ("x", "y"))
    b = ak.with_named_axis(ak.Array(data), ("u", "v"))
    with pytest.raises(ValueError, match="incompatible"):
        a * 2 + b
    with pytest.raises(ValueError, match="incompatible"):
        (lazy(a) * 2 + lazy(b)).compute(fuse=True)
