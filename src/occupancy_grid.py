"""Warehouse floor-plan definition and occupancy-grid construction.

The warehouse layout (shelf positions/sizes) is known ahead of time in this
simulation, so the occupancy grid used for planning is built directly from
that geometry rather than from a noisy sensor sweep. This stands in for the
mapping half of a real SLAM stack -- see the README "At production scale"
section for the honest accounting of what a real deployment would add
(a spinning lidar or depth camera feeding a live occupancy-grid update, plus
localization to correct for drift).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CELL_SIZE = 0.5  # meters per grid cell
GRID_W = 24  # columns  -> 12 m
GRID_H = 20  # rows     -> 10 m
WORLD_ORIGIN_X = -6.0  # world x of grid column 0's left edge
WORLD_ORIGIN_Y = -5.0  # world y of grid row 0's bottom edge

# Static shelf obstacles as axis-aligned boxes in world coordinates:
# (x_min, y_min, x_max, y_max). Laid out as three shelf rows with two
# aisles running through them, similar to a small pick-and-pack aisle.
SHELVES = [
    (-5.0, -4.0, -3.5, 3.5),   # left wall of shelving, long run
    (-1.5, -4.0, -0.5, -1.0),  # center-bottom shelf block
    (-1.5, 0.5, -0.5, 4.0),    # center-top shelf block
    (2.0, -4.0, 3.5, 1.5),     # right shelf block
    (2.0, 3.0, 3.5, 4.0),      # small right shelf cap
]

SHELF_HEIGHT = 1.0
ROBOT_RADIUS = 0.28  # used to inflate obstacles so planned cells keep clearance

# Named shelf-side pick locations: a point just outside a shelf face where the
# robot can park to reach an item sitting on that shelf. (label -> world x, y)
SHELF_LOCATIONS = {
    "shelf_a": (-3.0, 4.0),
    "shelf_b": (-1.0, -0.5),
    "shelf_c": (-1.0, 4.5),
    "shelf_d": (1.0, -3.5),
    "shelf_e": (4.0, 1.5),
}


@dataclass
class OccupancyGrid:
    grid: np.ndarray  # shape (GRID_H, GRID_W), 1 = blocked, 0 = free
    cell_size: float = CELL_SIZE
    origin_x: float = WORLD_ORIGIN_X
    origin_y: float = WORLD_ORIGIN_Y
    width: int = field(default=GRID_W)
    height: int = field(default=GRID_H)

    def world_to_cell(self, x: float, y: float) -> tuple[int, int]:
        col = int((x - self.origin_x) / self.cell_size)
        row = int((y - self.origin_y) / self.cell_size)
        return row, col

    def cell_to_world(self, row: int, col: int) -> tuple[float, float]:
        x = self.origin_x + (col + 0.5) * self.cell_size
        y = self.origin_y + (row + 0.5) * self.cell_size
        return x, y

    def in_bounds(self, cell: tuple[int, int]) -> bool:
        row, col = cell
        return 0 <= row < self.height and 0 <= col < self.width

    def is_free(self, cell: tuple[int, int]) -> bool:
        if not self.in_bounds(cell):
            return False
        row, col = cell
        return self.grid[row, col] == 0

    def free_cells(self) -> list[tuple[int, int]]:
        rows, cols = np.where(self.grid == 0)
        return list(zip(rows.tolist(), cols.tolist()))


def build_occupancy_grid(
    shelves: list[tuple[float, float, float, float]] = SHELVES,
    inflate: float = ROBOT_RADIUS,
) -> OccupancyGrid:
    """Rasterize the known shelf geometry into a binary occupancy grid.

    Each shelf's axis-aligned bounding box is inflated by the robot radius
    (a conservative clearance margin) before being marked blocked, so any
    planned path keeps the physical robot body clear of shelf collisions.
    """
    grid = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
    og = OccupancyGrid(grid=grid)

    for (x_min, y_min, x_max, y_max) in shelves:
        x_min -= inflate
        y_min -= inflate
        x_max += inflate
        y_max += inflate
        r0, c0 = og.world_to_cell(x_min, y_min)
        r1, c1 = og.world_to_cell(x_max, y_max)
        r0, r1 = sorted((max(r0, 0), min(r1, GRID_H - 1)))
        c0, c1 = sorted((max(c0, 0), min(c1, GRID_W - 1)))
        grid[r0:r1 + 1, c0:c1 + 1] = 1

    return og


def shelf_location_cell(og: OccupancyGrid, label: str) -> tuple[int, int]:
    x, y = SHELF_LOCATIONS[label]
    return og.world_to_cell(x, y)
