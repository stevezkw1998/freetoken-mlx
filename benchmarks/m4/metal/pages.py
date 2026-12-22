"""Darwin mincore residency snapshots. No data read, page touching or cache purge."""

import ctypes as c
import mmap
from pathlib import Path
import sys


def residency(directory: Path):
    if sys.platform != "darwin":
        raise RuntimeError("requires Darwin mincore")
    libc = c.CDLL(None, use_errno=True)
    libc.mmap.argtypes = [c.c_void_p, c.c_size_t, c.c_int, c.c_int, c.c_int, c.c_longlong]
    libc.mmap.restype = c.c_void_p
    libc.mincore.argtypes = [c.c_void_p, c.c_size_t, c.c_void_p]
    libc.munmap.argtypes = [c.c_void_p, c.c_size_t]
    pages = resident = 0
    for shard in sorted(directory.glob("model*.safetensors")):
        length = shard.stat().st_size
        count = (length + mmap.PAGESIZE - 1) // mmap.PAGESIZE
        vec = (c.c_ubyte * count)()
        with shard.open("rb") as f:
            ptr = libc.mmap(None, length, mmap.PROT_READ, mmap.MAP_SHARED, f.fileno(), 0)
            if ptr is None or ptr == c.c_void_p(-1).value:
                raise OSError(c.get_errno(), "mmap")
            try:
                if libc.mincore(ptr, length, vec):
                    raise OSError(c.get_errno(), "mincore")
                resident += sum(v & 1 for v in vec)
                pages += count
            finally:
                libc.munmap(ptr, length)
    return dict(resident_pages=resident, total_pages=pages, page_size=mmap.PAGESIZE,
                fraction=resident / pages)
