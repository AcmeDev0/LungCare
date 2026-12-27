"""Physical-coordinate transforms for three-dimensional image geometry."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TypeAlias

Vector3: TypeAlias = tuple[float, float, float]
Matrix3: TypeAlias = tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]


def _finite_vector(values: Vector3, name: str) -> None:
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        raise ValueError(f"{name} must contain three finite values.")


def _inverse(matrix: Matrix3) -> Matrix3:
    a, b, c = matrix
    determinant = (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )
    if not math.isfinite(determinant) or abs(determinant) <= 1e-12:
        raise ValueError("Direction-spacing transform must be invertible.")

    reciprocal = 1.0 / determinant
    return (
        (
            (b[1] * c[2] - b[2] * c[1]) * reciprocal,
            (a[2] * c[1] - a[1] * c[2]) * reciprocal,
            (a[1] * b[2] - a[2] * b[1]) * reciprocal,
        ),
        (
            (b[2] * c[0] - b[0] * c[2]) * reciprocal,
            (a[0] * c[2] - a[2] * c[0]) * reciprocal,
            (a[2] * b[0] - a[0] * b[2]) * reciprocal,
        ),
        (
            (b[0] * c[1] - b[1] * c[0]) * reciprocal,
            (a[1] * c[0] - a[0] * c[1]) * reciprocal,
            (a[0] * b[1] - a[1] * b[0]) * reciprocal,
        ),
    )


def _matvec(matrix: Matrix3, vector: Vector3) -> Vector3:
    return (
        sum(matrix[0][column] * vector[column] for column in range(3)),
        sum(matrix[1][column] * vector[column] for column in range(3)),
        sum(matrix[2][column] * vector[column] for column in range(3)),
    )


@dataclass(frozen=True)
class VolumeGeometry:
    """Image geometry in the image library's documented index/world convention.

    Dimensions, spacing, origin, and direction use the image reader's native
    axis ordering. This type does not impose LPS/RAS semantics or reorder axes.
    """

    dimensions: tuple[int, int, int]
    spacing: Vector3
    origin: Vector3
    direction: Matrix3

    def __post_init__(self) -> None:
        if len(self.dimensions) != 3 or any(
            type(size) is not int or size <= 0 for size in self.dimensions
        ):
            raise ValueError("dimensions must contain three positive integers.")
        _finite_vector(self.spacing, "spacing")
        if any(value <= 0 for value in self.spacing):
            raise ValueError("spacing values must be positive.")
        _finite_vector(self.origin, "origin")
        if len(self.direction) != 3 or any(len(row) != 3 for row in self.direction):
            raise ValueError("direction must be a 3x3 matrix.")
        if not all(
            math.isfinite(value)
            for row in self.direction
            for value in row
        ):
            raise ValueError("direction values must be finite.")
        _inverse(self.index_to_world_matrix)

    @property
    def index_to_world_matrix(self) -> Matrix3:
        return (
            (
                self.direction[0][0] * self.spacing[0],
                self.direction[0][1] * self.spacing[1],
                self.direction[0][2] * self.spacing[2],
            ),
            (
                self.direction[1][0] * self.spacing[0],
                self.direction[1][1] * self.spacing[1],
                self.direction[1][2] * self.spacing[2],
            ),
            (
                self.direction[2][0] * self.spacing[0],
                self.direction[2][1] * self.spacing[1],
                self.direction[2][2] * self.spacing[2],
            ),
        )

    @property
    def world_to_index_matrix(self) -> Matrix3:
        return _inverse(self.index_to_world_matrix)

    def index_to_world(self, index: Vector3) -> Vector3:
        _finite_vector(index, "index")
        offset = _matvec(self.index_to_world_matrix, index)
        return tuple(
            self.origin[axis] + offset[axis] for axis in range(3)
        )  # type: ignore[return-value]

    def world_to_continuous_index(self, world: Vector3) -> Vector3:
        _finite_vector(world, "world")
        displacement: Vector3 = (
            world[0] - self.origin[0],
            world[1] - self.origin[1],
            world[2] - self.origin[2],
        )
        return _matvec(
            self.world_to_index_matrix,
            displacement,
        )

    def contains_continuous_index(self, index: Vector3) -> bool:
        _finite_vector(index, "index")
        return all(
            0.0 <= index[axis] <= self.dimensions[axis] - 1
            for axis in range(3)
        )
