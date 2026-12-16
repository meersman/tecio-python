"""Construct a transient multiblock dataset with shared coordinates."""

import numpy as np

import tecio

ds = tecio.Dataset(title="Transient blocks")
for strand, offset in [(1, 0.0), (2, 1.0)]:
    x, y = np.meshgrid(
        np.linspace(offset, offset + 1.0, 4),
        np.linspace(0.0, 1.0, 3),
        indexing="ij",
    )
    for time in (0.0, 0.1, 0.2):
        ds.create_ordered_zone(
            title=f"block {strand}, t={time}",
            data={"x": x, "y": y, "p": 101325.0 + 500.0 * time + x},
            solution_time=time,
            strand_id=strand,
        )
ds.set_grid(x="x", y="y")
ds.write("transient.szplt")

# Process one block over time.
strand = [z for z in ds.zones if z.strand_id == 1]
strand.sort(key=lambda z: z.solution_time)
pressure_history = np.stack([z["p"] for z in strand])
assert pressure_history.shape == (3, 4, 3)
assert strand[0].get_array("x") is strand[1].get_array("x")
