"""Matplotlib rendering of the occupancy grid, planned path, and the robot's
actual executed trajectory -- used by the Streamlit dashboard."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.occupancy_grid import OccupancyGrid


def render_grid_and_path(grid: OccupancyGrid, path_cells: list, trajectory_xy: list,
                          start_cell: tuple, target_cell: tuple, title: str = ""):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(grid.grid, origin="lower", cmap="Greys", vmin=0, vmax=1, alpha=0.85)

    if path_cells:
        rows = [c[0] for c in path_cells]
        cols = [c[1] for c in path_cells]
        ax.plot(cols, rows, color="#3aa0ff", linewidth=2.5, label="planned path (A*)")

    if trajectory_xy and len(trajectory_xy) > 1:
        traj_cells = [grid.world_to_cell(x, y) for x, y in trajectory_xy]
        rows = [c[0] for c in traj_cells]
        cols = [c[1] for c in traj_cells]
        ax.plot(cols, rows, color="#ff8c00", linewidth=1.6, linestyle="--",
                 label="actual executed trajectory")

    sr, sc = start_cell
    tr, tc = target_cell
    ax.scatter([sc], [sr], color="#2ecc71", s=90, zorder=5, label="start")
    ax.scatter([tc], [tr], color="#e74c3c", s=90, zorder=5, marker="*", label="shelf target")

    ax.set_title(title)
    ax.set_xlabel("grid column")
    ax.set_ylabel("grid row")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig
