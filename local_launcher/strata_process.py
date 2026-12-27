"""Recover a Windows Strata listener previously started by this launcher profile."""

import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit

import strata_backend
from _vendor.strata_winjob import contain, start_contained

if os.name == "nt":
    import _winapi


def creation_ticks(handle):
    times = (ctypes.c_ulonglong * 4)()
    if not ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(int(handle)), *(
            ctypes.byref(times, i * 8) for i in range(4))):
        raise ctypes.WinError()
    return times[0]


class RecoveredProcess:
    stdout = None
    returncode = None

    def __init__(self, pid):
        self.pid = pid
        # Query, wait, set quota and terminate are required to identify and contain the listener.
        self._handle = subprocess.Handle(_winapi.OpenProcess(0x1000 | _winapi.SYNCHRONIZE | 0x100 | 1, False, pid))

    def poll(self):
        if _winapi.WaitForSingleObject(self._handle, 0) == _winapi.WAIT_OBJECT_0:
            self.returncode = _winapi.GetExitCodeProcess(self._handle)
        return self.returncode

    def wait(self, timeout=None):
        millis = _winapi.INFINITE if timeout is None else int(timeout * 1000)
        if _winapi.WaitForSingleObject(self._handle, millis) == _winapi.WAIT_TIMEOUT:
            raise subprocess.TimeoutExpired(str(self.pid), timeout)
        return self.poll()

    def kill(self):
        _winapi.TerminateProcess(self._handle, 1)


def last_launch(logfile):
    for suffix in ("", ".1", ".2", ".3"):
        path = Path(str(logfile) + suffix)
        if not path.is_file():
            continue
        for line in reversed(path.read_text(encoding="utf-8", errors="replace").splitlines()):
            if re.fullmatch(r"Process exited with code -?\d+", line):
                return None
            m = re.fullmatch(r"Started pid (\d+)(?:, created (\d+))?", line)
            if m:
                return int(m[1]), int(m[2]) if m[2] else None
    return None


_LISTENER = r"""
$ErrorActionPreference = 'Stop'
$OutputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$addresses = switch ($env:LLAMADESK_LISTENER_HOST) {
    'localhost' { '127.0.0.1'; '0.0.0.0'; '::1'; '::' }
    '127.0.0.1' { '127.0.0.1'; '0.0.0.0' }
    '::1' { '::1'; '::' }
}
$listeners = @(Get-NetTCPConnection -State Listen -LocalPort ([int]$env:LLAMADESK_LISTENER_PORT) -ErrorAction SilentlyContinue |
    Where-Object { $_.LocalAddress -in $addresses } | Select-Object -ExpandProperty OwningProcess -Unique)
if ($listeners.Count -ne 1) { return }
function Identity([int]$id) {
    $process = [Diagnostics.Process]::GetProcessById($id)
    try {
        $null = $process.Handle
        $row = Get-CimInstance Win32_Process -Filter "ProcessId=$id"
        if ($process.HasExited -or !$row) { return }
        @{ pid=$id; born=$process.StartTime.ToFileTimeUtc(); parent=[int]$row.ParentProcessId;
           image=$row.ExecutablePath; command=$row.CommandLine }
    } finally { $process.Dispose() }
}
$server = Identity $listeners[0]
if (!$server) { return }
$root = if ($server.pid -eq [int]$env:LLAMADESK_ROOT_PID) { $server }
        elseif ($server.parent -eq [int]$env:LLAMADESK_ROOT_PID) { Identity $server.parent }
if ($root) { @{server=$server; root=$root} | ConvertTo-Json -Compress }
"""


def recover(profile, directory, target, logfile):
    url = urlsplit(target["url"])
    if os.name != "nt" or url.hostname not in ("127.0.0.1", "::1", "localhost") or url.path not in ("", "/"):
        return None
    record = last_launch(logfile)
    if not record:
        return None
    try:
        root_handle = subprocess.Handle(_winapi.OpenProcess(0x1000 | _winapi.SYNCHRONIZE, False, record[0]))
    except OSError:
        return None
    if _winapi.WaitForSingleObject(root_handle, 0) == _winapi.WAIT_OBJECT_0:
        return None
    if record[1] and creation_ticks(root_handle) != record[1]:
        return None
    cmd, config = strata_backend.server_invocation(profile, directory)
    if not config.is_file() or url.port != int(cmd[-1]):
        return None
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    env = dict(os.environ, LLAMADESK_LISTENER_HOST=url.hostname, LLAMADESK_LISTENER_PORT=str(url.port),
               LLAMADESK_ROOT_PID=str(record[0]))
    raw = subprocess.check_output([str(shell), "-NoProfile", "-NonInteractive", "-Command", _LISTENER],
                                  env=env, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW)
    if not raw.strip():
        return None
    pair = json.loads(raw)
    server, root = pair["server"], pair["root"]
    if root["pid"] != record[0] or (record[1] and root["born"] != record[1]) or root["born"] > server["born"]:
        return None
    if Path(root["image"]) != Path(cmd[0]):
        return None
    tail = " " + subprocess.list2cmdline(cmd[1:])
    for row in (server, root):
        argv = row["command"]
        if not argv.endswith(tail) or Path(argv[:-len(tail)].strip('"')) != Path(row["image"]):
            return None
    # Legacy logs have only the PID. The launcher wrote server.json immediately before spawning it.
    if not record[1] and abs((root["born"] - 116444736000000000) / 1e7 - config.stat().st_mtime) > 60:
        return None
    process = RecoveredProcess(server["pid"])
    if creation_ticks(process._handle) != server["born"] or process.poll() is not None:
        return None
    contain(process)
    return process
