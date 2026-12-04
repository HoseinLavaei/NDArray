"""
ndarray.py

An N-dimensional array (NDArray) implemented on top of a single flat list.

Storage model
-------------
All N-dimensional data is stored in ONE flat Python list (`self._data`),
in row-major (C-style) order. The list is used only for storing values;
all index logic is computed explicitly by this class.

Offset / address calculation
----------------------------
For an array with shape (d0, d1, ..., d_{n-1}) the strides are:

    stride[n-1] = 1
    stride[i]   = stride[i+1] * d[i+1]          (row-major)

For an index tuple (i0, i1, ..., i_{n-1}) the flat offset is:

    offset = i0*stride[0] + i1*stride[1] + ... + i_{n-1}*stride[n-1]

Byte address of the element (when each element occupies `element_size`
bytes and the block starts at `base_address`):

    address = base_address + offset * element_size

Example: shape (2, 3, 4), index (1, 2, 3)
    strides = (12, 4, 1)
    offset  = 1*12 + 2*4 + 3*1 = 23
"""

from functools import reduce
from operator import mul
from typing import Any, Sequence, Tuple, Union

IndexType = Union[int, Tuple[int, ...]]


class NDArray:
    """A fixed-shape, N-dimensional array with read and assign access."""

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #
    def __init__(self, shape: Sequence[int], fill_value: Any = 0) -> None:
        """
        Create an array with the given shape.

        Args:
            shape: tuple or list of positive integers, e.g. (2, 3, 4).
            fill_value: value used to initialise every element.

        Raises:
            TypeError: if shape is not a tuple/list of ints.
            ValueError: if shape is empty or contains a non-positive dimension.
        """
        self._shape: Tuple[int, ...] = self._validate_shape(shape)
        self._ndim: int = len(self._shape)
        self._strides: Tuple[int, ...] = self._compute_strides(self._shape)
        self._size: int = reduce(mul, self._shape, 1)
        self._data: list = [fill_value] * self._size

    # ------------------------------------------------------------------ #
    # Read-only properties
    # ------------------------------------------------------------------ #
    @property
    def shape(self) -> Tuple[int, ...]:
        """Shape of the array, e.g. (2, 3, 4)."""
        return self._shape

    @property
    def ndim(self) -> int:
        """Number of dimensions."""
        return self._ndim

    @property
    def size(self) -> int:
        """Total number of elements."""
        return self._size

    @property
    def strides(self) -> Tuple[int, ...]:
        """Number of flat-list steps needed to advance one step along each axis."""
        return self._strides

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def assign(self, indices: IndexType, value: Any) -> None:
        """
        Store `value` at the element addressed by `indices`.

        Raises:
            TypeError / IndexError: see `get_offset`.
        """
        offset = self.get_offset(indices)
        self._data[offset] = value

    def read(self, indices: IndexType) -> Any:
        """
        Return the value stored at the element addressed by `indices`.

        Raises:
            TypeError / IndexError: see `get_offset`.
        """
        offset = self.get_offset(indices)
        return self._data[offset]

    def get_offset(self, indices: IndexType) -> int:
        """
        Compute the flat offset of the element at `indices`.

        offset = sum(index[i] * stride[i])

        Raises:
            TypeError: if an index is not an int (bool is rejected too).
            IndexError: if the number of indices differs from ndim, or an
                        index is outside [0, shape[axis]).
        """
        indices = self._normalize_indices(indices)
        return sum(idx * stride for idx, stride in zip(indices, self._strides))

    def address_of(
        self,
        indices: IndexType,
        base_address: int = 0,
        element_size: int = 1,
    ) -> int:
        """
        Compute the simulated memory address of the element at `indices`.

        address = base_address + offset * element_size

        Raises:
            TypeError: if base_address or element_size is not an int.
            ValueError: if base_address < 0 or element_size <= 0.
            TypeError / IndexError: see `get_offset`.
        """
        if isinstance(base_address, bool) or not isinstance(base_address, int):
            raise TypeError("base_address must be an int")
        if base_address < 0:
            raise ValueError("base_address must be non-negative")
        if isinstance(element_size, bool) or not isinstance(element_size, int):
            raise TypeError("element_size must be an int")
        if element_size <= 0:
            raise ValueError("element_size must be a positive int")

        return base_address + self.get_offset(indices) * element_size

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_shape(shape: Any) -> Tuple[int, ...]:
        if not isinstance(shape, (tuple, list)):
            raise TypeError("shape must be a tuple or list of integers")
        if len(shape) == 0:
            raise ValueError("shape must have at least one dimension")

        for axis, dim in enumerate(shape):
            if isinstance(dim, bool) or not isinstance(dim, int):
                raise TypeError(
                    f"dimension {axis} must be an int, got {type(dim).__name__}"
                )
            if dim <= 0:
                raise ValueError(
                    f"dimension {axis} must be positive, got {dim}"
                )
        return tuple(shape)

    @staticmethod
    def _compute_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
        """Row-major strides: stride[i] = product of shape[i+1:]."""
        strides = [1] * len(shape)
        for i in range(len(shape) - 2, -1, -1):
            strides[i] = strides[i + 1] * shape[i + 1]
        return tuple(strides)

    def _normalize_indices(self, indices: Any) -> Tuple[int, ...]:
        """Validate indices and return them as a tuple of ints."""
        # Allow a bare int as shorthand for a 1-D index.
        if isinstance(indices, int) and not isinstance(indices, bool):
            indices = (indices,)

        if not isinstance(indices, tuple):
            raise TypeError(
                "indices must be a tuple of ints "
                "(or a single int for 1-D arrays)"
            )
        if len(indices) != self._ndim:
            raise IndexError(
                f"expected {self._ndim} indices, got {len(indices)}"
            )

        for axis, (idx, dim) in enumerate(zip(indices, self._shape)):
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise TypeError(
                    f"index for axis {axis} must be an int, "
                    f"got {type(idx).__name__}"
                )
            if not 0 <= idx < dim:
                raise IndexError(
                    f"index {idx} is out of bounds for axis {axis} "
                    f"with size {dim}"
                )
        return indices

    # ------------------------------------------------------------------ #
    # Representation
    # ------------------------------------------------------------------ #
    def __repr__(self) -> str:
        return f"NDArray(shape={self._shape}, strides={self._strides})"


# ---------------------------------------------------------------------- #
# Demo
# ---------------------------------------------------------------------- #
if __name__ == "__main__":
    arr = NDArray((2, 3, 4))
    print(arr)                                   # NDArray(shape=(2, 3, 4), strides=(12, 4, 1))

    arr.assign((1, 2, 3), 99)
    print("offset of (1, 2, 3):", arr.get_offset((1, 2, 3)))   # 23
    print("value at (1, 2, 3):", arr.read((1, 2, 3)))          # 99
    print("address of (1, 2, 3):",
          arr.address_of((1, 2, 3), base_address=1000, element_size=4))  # 1092