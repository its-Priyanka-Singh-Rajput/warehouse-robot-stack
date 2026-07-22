from src.occupancy_grid import SHELF_LOCATIONS, build_occupancy_grid, shelf_location_cell


def test_grid_has_blocked_and_free_cells():
    grid = build_occupancy_grid()
    assert grid.grid.sum() > 0, "expected some cells blocked by shelves"
    assert grid.grid.sum() < grid.grid.size, "expected some free cells"


def test_world_to_cell_round_trip_is_stable():
    grid = build_occupancy_grid()
    x, y = 1.25, -2.5
    row, col = grid.world_to_cell(x, y)
    wx, wy = grid.cell_to_world(row, col)
    # round trip should land back within one cell of the original point
    assert abs(wx - x) <= grid.cell_size
    assert abs(wy - y) <= grid.cell_size


def test_shelf_locations_are_free_cells():
    grid = build_occupancy_grid()
    for label in SHELF_LOCATIONS:
        cell = shelf_location_cell(grid, label)
        assert grid.is_free(cell), f"shelf approach point {label} should not be inside an obstacle"


def test_out_of_bounds_cell_is_not_free():
    grid = build_occupancy_grid()
    assert not grid.is_free((-1, 0))
    assert not grid.is_free((grid.height, 0))
    assert not grid.is_free((0, grid.width))
