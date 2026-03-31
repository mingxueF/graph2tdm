import numpy as np
from typing import Type, Tuple, TypeVar
from types import ModuleType

from ..data.basis import PointBasis

__all__ = ["MatrixBlock"]

# This type will be
ArrayType = TypeVar("ArrayType")


class MatrixBlock:
    """Computes a fixed size matrix coming from the product of spherical harmonics.

    There are two things to note:
        - It computes a dense matrix.
        - It computes a fixed size matrix.

    It takes care of:
      - Determining what are the irreps needed to reproduce a certain block.
      - Converting from those irreps to the actual values of the block
        using the appropiate change of basis.

    This module doesn't implement any computation, so you need to pass one
    as stated in the ``operation`` parameter.

    Parameters
    -----------
    i_irreps: o3.Irreps
        The irreps of the matrix rows.
    j_irreps: o3.Irreps
        The irreps of the matrix columns.
    symmetry: str
        Symmetries that this matrix is expected to have. This should be indicated as documented
        in `e3nn.o3.ReducedTensorProducts`. As an example, for a symmetric matrix you would
        pass "ij=ji" here.
    operation_cls: Type[torch.nn.Module]
        Torch module used to actually do the computation. On initialization, it will receive
        the `irreps_out` argument from this module, specifying the shape of the output that
        it should produce.

        On forward, this module will just be a wrapper around the operation, so you should pass
        whatever arguments that the operation expects.
    **operation_kwargs: dict
        Any arguments needed for the initialization of the `operation_cls`.

    Returns
    -----------
    matrix: ArrayType
        A 2D tensor of shape (i_irreps.dim, j_irreps.dm) containing the output matrix.
    """

    block_shape: Tuple[int, int]
    block_size: int

    symm_transpose: bool

    numpy: ModuleType = np

    def __init__(
        self,
        i_basis: PointBasis,
        j_basis: PointBasis,
        operation_cls: Type,
        symm_transpose: bool = False,
        preprocessor=None,
        **operation_kwargs,
    ):
        super().__init__()
        self.symm_transpose = symm_transpose

        self.operation = operation_cls(
            i_basis=i_basis, j_basis=j_basis, **operation_kwargs
        )

    def _compute_block(self, *args, **kwargs):
        return self.operation(*args, **kwargs)

    def forward(self, *args, **kwargs):
        # Helper to zero the trace of square blocks.
        def _zero_trace_blocks(B):
            # B can be 2D (n, n) or 3D (k, n, n). Skip non-square blocks.
            try:
                ndim = B.ndim
            except Exception:
                # If B is not an array-like, return as is.
                return B

            if ndim < 2:
                return B

            n_rows = B.shape[-2]
            n_cols = B.shape[-1]
            if n_rows != n_cols:
                return B

            xp = self.numpy

            # Build an index for diagonal selection using the backend
            idx = xp.arange(n_rows)

            # Compute trace in a backend-agnostic way using diagonal indexing
            if ndim == 2:
                # B[idx, idx] works for numpy and torch (when idx is a tensor)
                tr = xp.sum(B[idx, idx])
                # make a copy/clone before mutating
                B = B.clone() if hasattr(B, "clone") else B.copy()
                B[idx, idx] -= tr / float(n_rows)
                return B
            elif ndim == 3:
                # For batched blocks, select diagonals per batch: B[:, idx, idx]
                tr = B[:, idx, idx].sum(-1)
                B = B.clone() if hasattr(B, "clone") else B.copy()
                # subtract tr/n from each diagonal
                B[:, idx, idx] -= (tr / float(n_rows))[:, None]
                return B

        if self.symm_transpose == False:
            out = self._compute_block(*args, **kwargs)
            return _zero_trace_blocks(out)
        else:
            forward = self._compute_block(*args, **kwargs)

            back_args = [
                (arg[1], arg[0]) if isinstance(arg, tuple) and len(arg) == 2 else arg
                for arg in args
            ]
            back_kwargs = {
                key: (value[1], value[0])
                if isinstance(value, tuple) and len(value) == 2
                else value
                for key, value in kwargs.items()
            }
            backward = self._compute_block(*back_args, **back_kwargs)

            # swap last two axes to transpose each block whether batched (k,n,n) or (n,n)
            averaged = (forward + self.numpy.swapaxes(backward, -1, -2)) / 2
            return _zero_trace_blocks(averaged)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
