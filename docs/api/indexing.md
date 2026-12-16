(qs-index-convention)=
# Indexing conventions

| Context | Indexing | Example |
|---------|----------|---------|
| Python reader/writer objects (`zone`, `variable`) | **0-based** | `r.zones[0]`, `zone.variables[2]` |
| `zone_index` / `var_index` properties | **0-based** | `r.zones[0].zone_index == 0` |
| `get_var_auxdata`/`get_zone_auxdata` arguments | **0-based** | `r.get_var_auxdata(0)` |
| `var_sharing` mapping values (source zone) | **0-based** zone number | `var_sharing={"x": 0}` → share from zone 0 |
| `con_sharing` argument | **0-based** zone number, or `None` | `con_sharing=0` → share from zone 0 |
| `node_map` connectivity arrays | **0-based** node indices | `np.array([[0, 1, 2]])` |
| `face_neighbors` cell/zone/face references | **0-based**, including the face ordinal | see {doc}`writers` |
| CLI `-z`/`-v` arguments (`tecextract`, `tecslice`, etc.) | **0-based** | `tecextract -z 0,2 -v 0,1` |
| `tecio.libtecio` function arguments (zone, var, node, face) | **1-based**, matches TecIO | `tec_zone_var_write_float_values(h, 1, 3, arr)` |
| Tecplot 360 GUI, macro language, and `.dat`/`.tec` ASCII text | **1-based**, Tecplot's own convention | `VARIABLES = "x", "y"` → variable 1 is `x` |
| `tec2mat` output (`.mat` struct fields) | **1-based**, so it reads naturally in MATLAB | `node_map`, `face_connections`, `var_shared_from` |

Everywhere in the Python API, `tecio` works in zero-based indices, the same
convention as NumPy arrays and Python lists. Two boundaries convert to
Tecplot's native one-based convention instead, since that's what the reader on
the other side expects: the raw `tecio.libtecio` C wrappers and the `tec2mat`
CLI's `.mat` output.
