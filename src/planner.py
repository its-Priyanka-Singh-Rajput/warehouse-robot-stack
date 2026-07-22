"""Grid path planning.

Implements A* search over the occupancy grid built in occupancy_grid.py.
This is a real implementation (binary heap, admissible octile heuristic,
8-connected grid with corner-cutting prevention) -- not a straight-line
stand-in -- because several trials place obstacles directly between the
robot's start cell and its target shelf cell, so the planner actually has
to route around them.
"""
from __future__ import annotations

import heapq
import math

from src.occupancy_grid import OccupancyGrid

Cell = tuple[int, int]

# 8-connected moves: (d_row, d_col, step_cost)
_MOVES = [
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
    (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)),
]


def _octile_heuristic(a: Cell, b: Cell) -> float:
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    return (dr + dc) + (math.sqrt(2) - 2) * min(dr, dc)


def astar(grid: OccupancyGrid, start: Cell, goal: Cell) -> list[Cell] | None:
    """Return a list of grid cells from start to goal inclusive, or None
    if no path exists (start/goal blocked, or goal unreachable)."""
    if not grid.is_free(start) or not grid.is_free(goal):
        return None
    if start == goal:
        return [start]

    open_heap: list[tuple[float, Cell]] = [(0.0, start)]
    came_from: dict[Cell, Cell] = {}
    g_score: dict[Cell, float] = {start: 0.0}
    closed: set[Cell] = set()

    while open_heap:
        _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == goal:
            return _reconstruct_path(came_from, current)
        closed.add(current)

        for dr, dc, cost in _MOVES:
            neighbor = (current[0] + dr, current[1] + dc)
            if not grid.is_free(neighbor):
                continue
            if dr != 0 and dc != 0:
                # prevent cutting across a blocked corner diagonally
                if not grid.is_free((current[0] + dr, current[1])) or \
                   not grid.is_free((current[0], current[1] + dc)):
                    continue
            tentative_g = g_score[current] + cost
            if tentative_g < g_score.get(neighbor, math.inf):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f_score = tentative_g + _octile_heuristic(neighbor, goal)
                heapq.heappush(open_heap, (f_score, neighbor))

    return None


def _reconstruct_path(came_from: dict[Cell, Cell], current: Cell) -> list[Cell]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def path_length_m(grid: OccupancyGrid, path: list[Cell]) -> float:
    total = 0.0
    for (r0, c0), (r1, c1) in zip(path, path[1:]):
        step = math.hypot(r1 - r0, c1 - c0)
        total += step * grid.cell_size
    return total
