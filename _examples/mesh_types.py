"""Write examples of mixed-element and polygonal surface zones."""

import numpy as np

import tecio

# A quadrilateral followed by a triangle, with one value per element.
mixed = tecio.Dataset(title="Mixed cells")
zone = mixed.create_femixed_zone(
    cell_shapes=[tecio.FeCellShape.QUADRILATERAL, tecio.FeCellShape.TRIANGLE],
    node_maps=[np.array([[0, 1, 2, 3]]), np.array([[1, 4, 2]])],
    data={
        "x": np.array([0.0, 1.0, 1.0, 0.0, 2.0]),
        "y": np.array([0.0, 0.0, 1.0, 1.0, 0.5]),
        "p": np.array([100.0, 150.0]),
    },
    locations={"p": "cell"},
)
mixed.set_grid(x="x", y="y")
mixed.validate(format="szplt", writable=True)
mixed.write("mixed.szplt")
assert zone.section_num_elements == (1, 1)

# Two adjacent square polygonal cells. Face 6 is shared by both cells.
polygons = tecio.Dataset(title="Polygonal cells")
zone = polygons.create_poly_zone(
    zone_type="FEPOLYGON",
    face_nodes=np.array([0, 1, 1, 2, 2, 5, 5, 4, 4, 3, 3, 0, 1, 4]),
    face_left_elements=np.array([0, 1, 1, 1, 0, 0, 0]),
    face_right_elements=np.array([-1, -1, -1, -1, -1, -1, 1]),
    data={
        "x": np.array([0.0, 1.0, 2.0, 0.0, 1.0, 2.0]),
        "y": np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
        "p": np.array([100.0, 150.0]),
    },
    locations={"p": "cell"},
)
polygons.set_grid(x="x", y="y")
polygons.validate(format="plt", writable=True)
polygons.write("polygons.plt")
assert zone.num_faces == 7
assert zone.num_elements == 2
