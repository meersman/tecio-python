## [Unreleased]

### Removed

- **Append modes.** `tecio.open(path, "a")` and `"a+"`, and the `AppendWrite` and
  `AppendReadWrite` classes they returned, are removed. To add zones to a file,
  load it with `tecio.Dataset`, add the zones and write it again. The append
  modes left an SZPLT reader open, and a failure while opening could hide its
  error and leave a temporary file beside the original.

### Fixed

- **Writers close after a failed aux flush.** If writing buffered aux data failed
  in `close`, the file stayed open; for PLT this blocked every later PLT write in
  the process.
