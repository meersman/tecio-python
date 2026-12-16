"""Create, analyze and round-trip a small ordered CFD field."""

import numpy as np

import tecio

# Construct an ordered plane with nodal velocity and cell-centered pressure.
x, y = np.meshgrid(
    np.linspace(0.0, 1.0, 4),
    np.linspace(0.0, 1.0, 3),
    indexing="ij",
)
ds = tecio.Dataset(title="Example flow")
zone = ds.create_ordered_zone(
    title="plane",
    data={"x": x, "y": y, "u": 2.0 + y, "v": 0.5 * x},
)
zone.add_variable("p", np.full((3, 2), 101325.0), location="cell")
ds.set_grid(x="x", y="y")

# Compute another nodal variable.
ds.add_variable("speed", lambda z: np.hypot(z["u"], z["v"]))
ds.units["speed"] = "m/s"
ds.units["p"] = "Pa"

# Write and read a native Tecplot file.
ds.validate(format="szplt", writable=True)
ds.write("flow.szplt")
back = tecio.Dataset("flow.szplt")

# Check that the value locations retain their shapes.
assert back.zones[0]["speed"].shape == (4, 3)
assert back.zones[0]["p"].shape == (3, 2)
np.testing.assert_allclose(back.zones[0]["speed"], np.hypot(2.0 + y, 0.5 * x))
