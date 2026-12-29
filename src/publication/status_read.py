"""Read the previous or next complete progress record without blocking atomic updates."""

import json
import os


def open_shared(path):
    """Use a short-lived Windows handle that permits replacing an open file."""
    if os.name != "nt":
        return path.open(encoding="utf-8")
    import ctypes
    import msvcrt
    from ctypes import wintypes

    # https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.restype = wintypes.HANDLE
    create.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    # GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, OPEN_EXISTING.
    handle = create(str(path), 0x80000000, 1 | 2 | 4, None, 3, 0, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    # https://docs.python.org/3/library/msvcrt.html#msvcrt.open_osfhandle
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        kernel.CloseHandle(wintypes.HANDLE(handle))
        raise
    return os.fdopen(fd, encoding="utf-8")


def latest(path):
    with open_shared(path) as file:
        return json.load(file)
