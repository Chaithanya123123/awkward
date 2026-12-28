# BSD 3-Clause License; see https://github.com/scikit-hep/awkward/blob/main/LICENSE

from __future__ import annotations

import itertools

import numpy as np
import pytest

import awkward as ak
from awkward._nplikes.shape import unknown_length
from awkward._nplikes.typetracer import TypeTracer

typetracer = TypeTracer.instance()

bounds = (None, -9, -6, -5, -4, -1, 0, 1, 4, 5, 6, 100)


@pytest.mark.parametrize("step", [None, -7, -2, -1, 1, 2, 7])
@pytest.mark.parametrize("length", [0, 1, 5])
def test_slice_length_matches_numpy(length, step):
    traced = typetracer.empty((length,), dtype=np.int64)
    concrete = np.empty(length, dtype=np.int64)
    for start, stop in itertools.product(bounds, bounds):
        where = slice(start, stop, step)
        assert traced[where].shape == concrete[where].shape, where


@pytest.mark.parametrize(
    "where", [slice(100, None, -1), slice(None, -100, -1), slice(100, -100, -2)]
)
def test_regular_array_slice_type(where):
    array = ak.to_regular(ak.Array(np.arange(12).reshape(3, 4)))
    traced = ak.Array(array.layout.to_typetracer())
    assert traced[:, where].type == array[:, where].type


@pytest.mark.parametrize("shape", [(6,), (2, 3), (-1, 2), (3, -1)])
def test_reshape_valid(shape):
    traced = typetracer.empty((6,), dtype=np.int64)
    assert typetracer.reshape(traced, shape).shape == np.empty(6).reshape(shape).shape


@pytest.mark.parametrize("shape", [(4,), (2, 2), (0,), (-1, 4)])
def test_reshape_wrong_size(shape):
    with pytest.raises(ValueError, match="cannot reshape"):
        np.empty(6).reshape(shape)
    with pytest.raises(ValueError, match="cannot reshape"):
        typetracer.reshape(typetracer.empty((6,), dtype=np.int64), shape)


def test_reshape_unknown_length():
    unknown = typetracer.empty((unknown_length,), dtype=np.int64)
    assert typetracer.reshape(unknown, (4,)).shape == (4,)

    known = typetracer.empty((6,), dtype=np.int64)
    assert typetracer.reshape(known, (unknown_length, 4))._shape[1] == 4


@pytest.mark.parametrize("shapes", [((3,), (1,)), ((2, 3), (1, 3)), ((2,), (3,))])
def test_stack_requires_equal_shapes(shapes):
    with pytest.raises(ValueError, match="same shape"):
        np.stack([np.empty(shape) for shape in shapes])
    with pytest.raises(ValueError, match="same shape"):
        typetracer.stack([typetracer.empty(shape, dtype=np.int64) for shape in shapes])


def test_stack_keeps_known_and_unknown_lengths():
    known = typetracer.empty((3,), dtype=np.int64)
    unknown = typetracer.empty((unknown_length,), dtype=np.int64)
    assert typetracer.stack([known, known]).shape == (2, 3)
    assert typetracer.stack([known, unknown])._shape[0] == 2
