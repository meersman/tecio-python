<!-- Draft for a later release: Zone.gradient is private until the methods for
     unstructured zones are settled. Not part of the Sphinx build. -->

## Gradients

{meth}`Zone.gradient <tecio.Zone.gradient>` differentiates a variable or a
vector along the grid. A scalar gives a {class}`~tecio.Vector`, a vector a
{class}`~tecio.Tensor` with `T["XY"]` the derivative of the X component along
y, so the usual flow quantities follow from the tensor operations:

```python
grad = zone.gradient("Velocity")
zone["divergence"] = grad.trace()
strain = grad.symmetric_part()
rotation = grad.antisymmetric_part()
zone["Q"] = 0.5 * (rotation.double_dot(rotation) - strain.double_dot(strain))
zone["vorticity_z"] = grad["YX"] - grad["XY"]
zone.set_vector("grad_p", zone.gradient("p"))
```

The gradient is at the location of the values. ORDERED zones with nodal values
use second-order differences along the grid lines with the grid metrics, exact
for a quadratic on a uniform grid; cell-centered values of an ORDERED zone are
differentiated the same way on the grid of cell centers. Other zones fit a
linear function to the corners of each cell (exact for a linear field) and
average the cells around each node. Cell-centered values of unstructured zones
are averaged to the nodes first, which is first order at the boundary. On a
surface, the gradient lies in its tangent plane.

