"""Project tools for Big Sky."""

import os

# NumPy and SciPy each start an OpenBLAS thread per core on import, which spin for seconds of processor time. The
# matrices here have two or three columns, so further threads never pay for themselves. Takes effect if bigsky is
# imported before NumPy.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from .project import ProjectWorkspace, TileGrid

__all__ = ["ProjectWorkspace", "TileGrid"]
