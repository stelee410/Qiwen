"""APFS clone for distinct vnode, never sequentially warm the timed expert file."""

from prepare import PACK
import ctypes, os, sys
from pathlib import Path


def clone(dst):
    fn = ctypes.CDLL(None, use_errno=True).clonefile
    fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
    if fn(os.fsencode(PACK), os.fsencode(dst), 0):
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    if dst.stat().st_size != PACK.stat().st_size or dst.samefile(PACK):
        raise RuntimeError("bad APFS clone")


if __name__ == "__main__":
    clone(Path(sys.argv[1]))
