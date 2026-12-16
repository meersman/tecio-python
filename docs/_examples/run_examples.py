"""Execute the user-guide examples in isolated temporary directories."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
EXAMPLES = (
    "dataset_quickstart.py",
    "transient_blocks.py",
    "mesh_types.py",
    "split_solution.py",
)

for name in EXAMPLES:
    print(f"Running {name}", flush=True)
    with TemporaryDirectory() as work:
        subprocess.run([sys.executable, str(HERE / name)], cwd=work, check=True)
