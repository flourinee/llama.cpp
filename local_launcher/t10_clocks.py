"""Identify the CUDA adapters used by inference roots owned by Llama Desk on Windows."""

import ctypes
import functools
import json
import mmap
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

SCRIPT = Path(__file__).with_name("t10-clocks.ps1")
_watch_lock = threading.Lock()
_watcher = None
_launcher_lease = None


@functools.lru_cache(maxsize=1)
def windows_driver():
    if os.name != "nt":
        return False
    smi = Path(os.environ["SystemRoot"]) / "System32/nvidia-smi.exe"
    try:
        names = subprocess.check_output([str(smi), "--query-gpu=name", "--format=csv,noheader"],
                                        stderr=subprocess.DEVNULL, timeout=8, creationflags=subprocess.CREATE_NO_WINDOW)
        return b"Tesla T10" in names.splitlines()
    except (OSError, subprocess.SubprocessError):
        return False


def placement_command(command, env):
    if not windows_driver():
        return command
    # llama.cpp reports the real allocation devices at trace verbosity, after placement and fitting.
    key = "LLAMA_ARG_LOG_VERBOSITY"
    if env.get(key, "3").isdigit() and int(env.get(key, "3")) < 4:
        env[key] = "4"
    args = list(command)
    for i, arg in enumerate(command):
        flag, sep, value = arg.partition("=")
        if flag not in ("-lv", "--verbosity", "--log-verbosity"):
            continue
        if not sep and i + 1 == len(command):
            continue
        value = value if sep else command[i + 1]
        if value.isdigit() and int(value) < 4:
            if sep:
                args[i] = flag + "=4"
            else:
                args[i + 1] = "4"
    return [arg for arg in args if arg != "--log-disable"]


def start_watcher(log):
    global _watcher, _launcher_lease
    if not windows_driver():
        return
    with _watch_lock:
        if _launcher_lease is None:
            _launcher_lease = mmap.mmap(-1, 1, tagname="Local\\LlamaDesk.T10.Launchers")
        if _watcher is not None and _watcher.poll() in (None, 3):
            return
        system = Path(os.environ["SystemRoot"]) / "System32"
        shell = system / "WindowsPowerShell/v1.0/powershell.exe"
        process = subprocess.Popen(
            [str(shell), "-NoProfile", "-NonInteractive", "-File", str(SCRIPT), "-OwnerId", str(os.getpid())],
            cwd=system, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW)
        _watcher = process

    def report():
        with process.stdout:
            for line in process.stdout:
                log("[T10 clocks] " + line.decode("utf-8", "replace").strip())
        if process.wait():
            log("[T10 clocks] Clock control stopped. See the messages above.")

    threading.Thread(target=report, daemon=True).start()


def _cuda_bus_ids():
    # A separate process inherits the engine's CUDA_VISIBLE_DEVICES and CUDA_DEVICE_ORDER.
    driver = ctypes.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32/nvcuda.dll"))
    if driver.cuInit(0):
        return {}
    count = ctypes.c_int()
    if driver.cuDeviceGetCount(ctypes.byref(count)):
        return {}
    result = {}
    for ordinal in range(count.value):
        dev = ctypes.c_int()
        bus = ctypes.create_string_buffer(32)
        if not driver.cuDeviceGet(ctypes.byref(dev), ordinal) and not driver.cuDeviceGetPCIBusId(bus, len(bus), dev):
            result["CUDA" + str(ordinal)] = bus.value.decode("ascii").lower()
    return result


def _indices(value):
    items = value if isinstance(value, (list, tuple)) else str(value).split(",")
    return [int(str(i).strip()) for i in items if str(i).strip().isdecimal()]


class ModelClocks:
    def __init__(self, process, profile, env, log):
        self.pid = process.pid
        self.env = env
        self.log = log
        self.leases = {}
        self.present = None
        self.buses = {}
        self.meta_devices = []
        self.resolved = False
        self.strata = profile.get("backend") == "strata"
        self.enabled = windows_driver()
        self.quiet = self.enabled and not self.strata and "--log-disable" in profile.get("argv", ())
        if not self.enabled or not self.strata:
            return
        cfg = profile.get("strata", {})
        cards = _indices(cfg.get("gpu"))
        if not cards and isinstance(cfg.get("gpu_roles"), dict):
            cards = [index for index, role in cfg["gpu_roles"].items() if role != "off"]
        if isinstance(cfg.get("replicas"), list):
            groups = [g.get("gpus") if isinstance(g, dict) else g for g in cfg["replicas"]]
            if len(groups) > 1:
                cards = [i for group in groups for i in _indices(group)]
        args = profile.get("argv", [])
        override = next((args[i + 1] for i, arg in enumerate(args[:-1]) if arg == "--gpu"), None)
        if override is not None:
            cards = _indices(override)
        elif "CUDA_VISIBLE_DEVICES" in profile.get("env", {}):
            for bus in self.resolve_buses().values():
                self.claim("strata-pci-" + bus[-12:])
            cards = []
        for card in _indices(cards):
            self.claim("index-" + str(card))
        vision = cfg.get("vision") or {}
        if isinstance(vision, dict) and vision.get("gpu") and str(vision.get("cuda_device", "")).isdecimal():
            self.claim("vision-" + str(int(vision["cuda_device"])))
        if not cards and not self.resolved and not cfg.get("gpu_roles") and not cfg.get("gpu_none"):
            self.claim("strata")

    def resolve_buses(self):
        self.resolved = True
        try:
            raw = subprocess.check_output([sys.executable, "-I", str(Path(__file__).resolve()), "--cuda-buses"],
                                          env=self.env, timeout=10, stderr=subprocess.DEVNULL,
                                          creationflags=subprocess.CREATE_NO_WINDOW)
            self.buses.update(json.loads(raw))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.log("[T10 clocks] Could not resolve CUDA PCI addresses: " + str(exc))
        return self.buses

    def claim(self, selector):
        if selector in self.leases:
            return
        try:
            name = "Local\\LlamaDesk.T10.Model.%d.%s" % (self.pid, selector)
            self.leases[selector] = mmap.mmap(-1, 1, tagname=name)
            if self.present is None:
                self.present = mmap.mmap(-1, 1, tagname="Local\\LlamaDesk.T10.ActiveModels")
                start_watcher(self.log)
        except OSError as exc:
            self.log("[T10 clocks] " + str(exc))

    def observe(self, line):
        if not self.enabled or self.strata:
            return
        if "\x1b" in line:
            line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        if "entering sleeping state" in line:
            self.close()
            return
        if "creating a Meta device" in line:
            self.meta_devices.clear()
        member = re.search(r"llama_prepare_model_devices:\s*- device \d+: (CUDA\d+)\b", line)
        if member:
            self.meta_devices.append(member[1])
        if "using device CUDA" in line:
            match = re.search(r"using device (CUDA\d+)\b.*?\(([0-9a-fA-F]{4,8}:[\da-fA-F]{2}:[\da-fA-F]{2}\.[0-7])\)", line)
            if match:
                self.buses[match[1]] = match[2].lower()[-12:]
        match = re.search(r"\b(CUDA\d+|Meta\([^)]*\))(?:_Split)?\s+(?:[\w -]+?\s+)?buffer size\s*=\s*(\d+(?:\.\d+)?)\s+MiB", line)
        if not match or float(match[2]) <= 0:
            match = re.search(r"using (CUDA\d+) backend\b", line)
        if not match:
            return
        devices = self.meta_devices if match[1].startswith("Meta(") else [match[1]]
        if not self.resolved and any(d not in self.buses for d in devices):
            self.resolve_buses()
        for device in devices:
            bus = self.buses.get(device)
            if bus:
                self.claim("pci-" + bus[-12:])

    def close(self):
        for lease in self.leases.values():
            lease.close()
        self.leases.clear()
        if self.present is not None:
            self.present.close()
            self.present = None


if __name__ == "__main__" and sys.argv[1:] == ["--cuda-buses"]:
    print(json.dumps(_cuda_bus_ids()))
