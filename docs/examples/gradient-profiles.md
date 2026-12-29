# Gradient profiles at a wall

Compare the gradient methods along a grid line from the wall, on the same nodes
as an ORDERED zone, bricks and tetrahedra, as in the user guide's
{ref}`wall-normal profiles <gradients-wall-normal>`. Every sample is drawn,
the wall and the first layer of cells included, and in the synthetic case each
estimate is compared with the exact derivative at its own point; `--table`
prints the errors. It needs matplotlib.

{download}`Python source <../_examples/gradient_profiles.py>`

```{literalinclude} ../_examples/gradient_profiles.py
:language: python
```
