import numpy as np

from src.occupancy_grid import OccupancyGrid, build_occupancy_grid
from src.planner import astar, path_length_m


def test_astar_finds_path_around_real_shelf_layout():
    grid = build_occupancy_grid()
    start = (0, 0)
    goal = (19, 23)
    assert grid.is_free(start) and grid.is_free(goal)
    path = astar(grid, start, goal)
    assert path is not None
    assert path[0] == start
    assert path[-1] == goal
    # every cell on the path must be free (no cutting through shelves)
    for cell in path:
        assert grid.is_free(cell)


def test_astar_returns_none_when_goal_is_unreachable():
    grid_data = np.zeros((5, 5), dtype=np.uint8)
    grid_data[2, :] = 1  # wall splitting the grid with no gap
    grid = OccupancyGrid(grid=grid_data, width=5, height=5)
    path = astar(grid, (0, 0), (4, 4))
    assert path is None


def test_astar_routes_around_a_wall_with_a_gap():
    grid_data = np.zeros((7, 7), dtype=np.uint8)
    grid_data[3, :] = 1
    grid_data[3, 6] = 0  # single gap at the far right
    grid = OccupancyGrid(grid=grid_data, width=7, height=7)
    path = astar(grid, (0, 0), (6, 0))
    assert path is not None
    # a naive straight-line move from (0,0) to (6,0) would cross row 3 at
    # column 0, which is blocked -- so a real path must detour through col 6
    assert any(cell[1] == 6 for cell in path)


def test_path_length_matches_step_count_for_straight_line():
    grid = build_occupancy_grid()
    path = [(1, 1), (1, 2), (1, 3), (1, 4)]
    length = path_length_m(grid, path)
    assert abs(length - 3 * grid.cell_size) < 1e-9
