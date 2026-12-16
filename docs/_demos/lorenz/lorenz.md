# Lorenz attractor animation

This example writes a time-dependent trajectory to a Tecplot SZL file for
animation in Tecplot 360. The Lorenz system,

$$
\dot{x}=\sigma(y-x),\qquad
\dot{y}=x(\rho-z)-y,\qquad
\dot{z}=xy-\beta z,
$$

is integrated with a fourth-order Runge–Kutta method using
$\sigma=10$, $\rho=28$, $\beta=8/3$, and $\Delta t=0.01$.
The resulting coordinate arrays contain 5000 points.

```{figure} lorenz.gif
:alt: Animated Lorenz trajectory with a particle following the curve.
:class: dark-light
:width: 100%

Animation of the trajectory, colored by relative time.
```

## Representing the animation

The file contains three kinds of ordered zones:

| Zone | Strand | Data |
|---|---|---|
| Reference trajectory | 0 | The complete trajectory, static |
| Growing trajectory | 1 | All points through the current frame |
| Particle | 2 | The current point |

Each moving strand has the same sequence of solution times, allowing
Tecplot to display the trajectory and particle together. The variables
`t` and `tau` describe absolute and relative sample time for coloring
the growing curve. They are passive in the reference and particle zones.

## Writing the file

Once the trajectory has been computed, the file-writing code consists
of calls to {meth}`~tecio.TecplotSzlWriter.write_ordered_zone`. The
context manager opens and closes the output file.

```{literalinclude} lorenz.py
:language: python
:lines: 49-82
```

## Visualizing the result

Run the {download}`Python script <lorenz.py>` (requires NumPy and tqdm)
to generate `lorenz.szplt`. With Tecplot 360 installed, run the
{download}`macro <lorenz.mcr>` in the same directory. The macro also uses
the {download}`animation keyframes <animation.keyframe>`.

```bash
python lorenz.py
tec360 -b lorenz.mcr
```

The macro exports `lorenz.mp4`, which can be converted to an animated GIF.
The GIF above is included with the example.

See {doc}`../../user-guide/sharing` for more on strands and transient data.
