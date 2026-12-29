## [Unreleased]

### Changed

- **Appending aborts on error.** An exception inside a `with tecio.open(path, "a")`
  or `"a+"` block now discards the new zones and leaves the original file
  unchanged. Before, the partial session replaced the original.

### Fixed

- **Append released its handles.** Appending to an SZPLT file left the reader of
  the original file open, holding a descriptor on the replaced file until the
  process exited. Both modes now close it.
- **Append cleanup after failures.** A bad writer option raised
  `UnboundLocalError` instead of its own error. A failure while opening,
  finalising or replacing could leave a hidden temporary file or open handles.
  The original error is now raised, and the temporary file and every handle are
  cleaned up, without touching the original file.
- **Writers close after a failed aux flush.** If writing buffered aux data failed
  in `close`, the file stayed open; for PLT this blocked every later PLT write in
  the process.
