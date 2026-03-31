import os
import sys
import numpy as np

# Ensure 'src' is on sys.path so we can import the package as installed in-source
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from graph2mat.core.data.basis import PointBasis
from graph2mat.core.modules.matrixblock import MatrixBlock


class DummyOperation:
    def __init__(self, i_basis=None, j_basis=None, **kwargs):
        # infer output size from bases
        self.i_basis = i_basis
        self.j_basis = j_basis

    def __call__(self, *args, **kwargs):
        # produce a batched set of blocks (k, n, n)
        n = self.i_basis.basis_size
        k = 2
        rng = np.random.RandomState(0)
        # create blocks with non-zero trace
        B = rng.randn(k, n, n)
        # make diagonal large to ensure non-zero trace
        for i in range(k):
            B[i, :, :] += np.eye(n) * (i + 1) * 5.0
        return B


def test_matrixblock_zero_trace_no_symm():
    pb = PointBasis(type="A", R=1.0, basis=[3])
    mb = MatrixBlock(i_basis=pb, j_basis=pb, operation_cls=DummyOperation)

    out = mb()
    # out should be shape (k, n, n)
    assert out.ndim == 3
    traces = np.trace(out, axis1=1, axis2=2)
    assert np.allclose(traces, 0.0, atol=1e-8)


def test_matrixblock_zero_trace_with_symm():
    pb = PointBasis(type="A", R=1.0, basis=[3])
    mb = MatrixBlock(i_basis=pb, j_basis=pb, operation_cls=DummyOperation, symm_transpose=True)

    out = mb()
    assert out.ndim == 3
    traces = np.trace(out, axis1=1, axis2=2)
    assert np.allclose(traces, 0.0, atol=1e-8)
