"""Opt this process out of Windows power throttling (EcoQoS / efficiency mode) and raise priority."""
import sys
def disable_throttling():
    if sys.platform != "win32": return None
    import ctypes
    from ctypes import wintypes
    class PPTS(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.SetProcessInformation.restype = wintypes.BOOL
    k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    h = k.GetCurrentProcess(); s = PPTS(1, 0x1 | 0x4, 0)
    ok = k.SetProcessInformation(h, 4, ctypes.byref(s), ctypes.sizeof(s))
    pr = k.SetPriorityClass(h, 0x00000020)  # NORMAL priority (share fairly with other jobs)
    return bool(ok), bool(pr), ctypes.get_last_error()
