"""Round-trip a grid and cell-centered-only solution as a pair of files."""

import numpy as np

import tecio

ds = tecio.Dataset(title="Thin ordered plane")
x, y = np.meshgrid(np.arange(4.0), np.arange(2.0), indexing="ij")
zone = ds.create_ordered_zone(
    title="block",
    data={"x": x, "y": y, "p": np.full((3, 1), 101325.0)},
    locations={"p": "cell"},
    solution_time=0.25,
    strand_id=1,
)
ds.set_grid(x="x", y="y")

ds.validate(writable=True, grid="grid.szplt")
ds.write("solution.szplt", grid="grid.szplt")
back = tecio.Dataset(["grid.szplt", "solution.szplt"])
assert back.file_type == tecio.FileType.FULL
assert back.zones[0]["p"].shape == (3, 1)
assert back.zones[0].solution_time == 0.25
assert back.zones[0].strand_id == 1
np.testing.assert_array_equal(back.zones[0]["x"], x)
np.testing.assert_array_equal(back.zones[0]["p"], zone["p"])
