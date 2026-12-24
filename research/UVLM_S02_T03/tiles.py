"""Optional source tiling for T02's batch ABI."""

from pathlib import Path
import ctypes
import numpy as np
from fluid import batch


def install():
    ptr = np.ctypeslib.ndpointer(np.float64, 2, flags="C_CONTIGUOUS")
    batch.lib = ctypes.CDLL(str(Path("private/tiled.so").resolve()))
    batch.lib.velocity.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ptr,
        ptr,
        ptr,
        ctypes.c_int,
    ]
    batch.lib.velocity.restype = None
