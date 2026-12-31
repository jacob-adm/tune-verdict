# SPDX-License-Identifier: Apache-2.0
"""Background processes on Windows, which has no process groups: each is held in a job, together
with everything it starts, so that all of it can be ended."""
import ctypes
import errno
import subprocess
import time
from ctypes import wintypes

CREATE_SUSPENDED = 0x4
CREATE_BREAKAWAY_FROM_JOB = 0x1000000
STOPPED = 143  # the exit code of a stopped process, as a shell reports SIGTERM elsewhere

kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.CreateJobObjectW.restype = wintypes.HANDLE
kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
kernel32.QueryInformationJobObject.argtypes = (
    wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p)
kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
ntdll = ctypes.WinDLL("ntdll")
ntdll.NtResumeProcess.argtypes = (wintypes.HANDLE,)


class _Accounting(ctypes.Structure):
    _fields_ = [("times", ctypes.c_int64 * 4), ("faults", wintypes.DWORD),
                ("total", wintypes.DWORD), ("active", wintypes.DWORD),
                ("terminated", wintypes.DWORD)]


class _Memory(ctypes.Structure):
    _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD),
                ("physical", ctypes.c_uint64), ("others", ctypes.c_uint64 * 6)]


def memory():
    """This machine's memory in bytes, or None."""
    state = _Memory(length=ctypes.sizeof(_Memory))
    return state.physical if kernel32.GlobalMemoryStatusEx(ctypes.byref(state)) else None


def start(argv, **options):
    """Start ARGV without a console window, in a job of its own (process.job). It is put there
    before it runs, so nothing it starts is outside. Closing the job ends nothing: the process
    outlives this one."""
    flags = subprocess.CREATE_NO_WINDOW | CREATE_SUSPENDED
    try:  # a client may hold this server in a job that ends with it; leave that job if allowed
        process = subprocess.Popen(argv, creationflags=flags | CREATE_BREAKAWAY_FROM_JOB,
                                   **options)
    except PermissionError:
        process = subprocess.Popen(argv, creationflags=flags, **options)
    process.job = None
    try:
        process.job = kernel32.CreateJobObjectW(None, None)
        if not process.job or not kernel32.AssignProcessToJobObject(process.job,
                                                                    int(process._handle)):
            raise ctypes.WinError(ctypes.get_last_error())
        if ntdll.NtResumeProcess(int(process._handle)):
            raise OSError(errno.EPERM, "Windows did not let the process run")
    except BaseException:
        process.kill()
        process.wait()
        if process.job:
            kernel32.CloseHandle(process.job)
        raise
    return process


def running(process):
    """How many processes are left in the job of PROCESS."""
    state = _Accounting()
    if not kernel32.QueryInformationJobObject(process.job, 1, ctypes.byref(state),
                                              ctypes.sizeof(state), None):
        raise ctypes.WinError(ctypes.get_last_error())
    return state.active


def end(process, seconds):
    """End PROCESS and everything it started, and wait until it is gone, at most SECONDS."""
    kernel32.TerminateJobObject(process.job, STOPPED)
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and (process.poll() is None or running(process)):
        time.sleep(0.05)
