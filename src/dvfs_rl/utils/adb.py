"""ADB wrapper for device communication."""

from __future__ import annotations

import subprocess
import time as _time
from typing import Dict, List, Optional


class ADB:
    """Thin wrapper around adb CLI commands."""

    def __init__(self, serial: str = "", binary: str = "adb"):
        self.serial = serial.strip()
        self.binary = binary

    def _base_cmd(self) -> List[str]:
        cmd = [self.binary]
        if self.serial:
            cmd += ["-s", self.serial]
        return cmd

    def run(self, *args: str, timeout: int = 5) -> str:
        cmd = self._base_cmd() + list(args)
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
        )
        return result.stdout.strip()

    def shell(self, command: str, timeout: int = 5) -> str:
        return self.run("shell", command, timeout=timeout)

    def pull(self, remote: str, local: str, timeout: int = 30) -> str:
        return self.run("pull", remote, local, timeout=timeout)

    def push(self, local: str, remote: str, timeout: int = 30) -> str:
        return self.run("push", local, remote, timeout=timeout)

    def root(self) -> str:
        return self.run("root", timeout=10)

    def wait_for_device(self) -> str:
        return self.run("wait-for-device", timeout=30)

    # ── DCVS sysfs helpers ──────────────────────────────────────

    DCVS_BASE = "/sys/class/kgsl/kgsl-3d0/gmu/dcvs_tunables"

    def read_dcvs_param(self, name: str) -> Optional[str]:
        try:
            return self.shell(f"cat {self.DCVS_BASE}/{name}")
        except Exception:
            return None

    def write_dcvs_param(self, name: str, value: int) -> bool:
        try:
            self.shell(f"echo {value} > {self.DCVS_BASE}/{name}")
            actual = self.read_dcvs_param(name)
            return actual == str(value)
        except Exception:
            return False

    def write_dcvs_params(
        self,
        first_step_down: int,
        penalty_down: int,
        penalty_up: int,
        strict_frame: int,
    ) -> bool:
        ok = True
        for name, val in [
            ("first_step_down", first_step_down),
            ("penalty_down", penalty_down),
            ("penalty_up", penalty_up),
            ("strict_frame", strict_frame),
        ]:
            if not self.write_dcvs_param(name, val):
                ok = False
        return ok

    def get_gpu_freq_mhz(self) -> float:
        try:
            return float(self.shell("cat /sys/class/kgsl/kgsl-3d0/clock_mhz"))
        except (ValueError, subprocess.TimeoutExpired):
            return 0.0

    def get_gpu_busy_pct(self) -> float:
        try:
            parts = self.shell("cat /sys/class/kgsl/kgsl-3d0/gpubusy").split()
            if len(parts) >= 2:
                busy, total = int(parts[0]), int(parts[1])
                return (busy / total * 100.0) if total > 0 else 0.0
        except Exception:
            pass
        return 0.0

    def get_fps(self) -> float:
        """Read real-time FPS via SurfaceFlinger frame stats."""
        try:
            raw = self.shell(
                "dumpsys SurfaceFlinger --latency 'SurfaceView'",
                timeout=3,
            )
            lines = [l.strip() for l in raw.splitlines() if l.strip()]
            if len(lines) < 3:
                return 0.0
            timestamps = []
            for line in lines[1:]:
                parts = line.split()
                if len(parts) >= 3:
                    ts = int(parts[1])
                    if ts > 0:
                        timestamps.append(ts)
            if len(timestamps) < 2:
                return 0.0
            duration_s = (timestamps[-1] - timestamps[0]) / 1e9
            if duration_s <= 0:
                return 0.0
            return (len(timestamps) - 1) / duration_s
        except Exception:
            return 0.0

    def get_gpu_power_mw(self) -> float:
        """Read GPU power in milliwatts.

        Fallback chain: powercap gpu counter → sysfs gpu_power → battery current.
        """
        # 1) powercap differential (quick 0.2s sample)
        try:
            e1 = int(self.shell("cat /sys/class/powercap/qpt:0:2/energy_uj"))
            _time.sleep(0.2)
            e2 = int(self.shell("cat /sys/class/powercap/qpt:0:2/energy_uj"))
            delta = e2 - e1
            if delta < 0:
                delta += 1 << 64
            return delta / (0.2 * 1000.0)
        except Exception:
            pass
        # 2) sysfs gpu_power
        try:
            raw = self.shell("cat /sys/class/kgsl/kgsl-3d0/devfreq/gpu_power")
            return float(raw)
        except Exception:
            pass
        # 3) battery current fallback
        try:
            raw = self.shell(
                "cat /sys/class/power_supply/battery/current_now",
            )
            current_ua = float(raw)
            return abs(current_ua) / 1000.0
        except Exception:
            return 0.0

    # ── Powercap energy counters ─────────────────────────────────

    POWERCAP_NODES = {
        "soc":   "/sys/class/powercap/qpt:0:0/energy_uj",
        "cpu_m": "/sys/class/powercap/qpt:0:1/energy_uj",
        "gpu":   "/sys/class/powercap/qpt:0:2/energy_uj",
        "nsp":   "/sys/class/powercap/qpt:0:3/energy_uj",
    }

    def read_energy_uj(self) -> Dict[str, int]:
        """Read all powercap energy counters in one ADB call."""
        paths = list(self.POWERCAP_NODES.values())
        raw = self.shell("cat " + " ".join(paths), timeout=3)
        lines = [l.strip() for l in raw.splitlines() if l.strip()]
        names = list(self.POWERCAP_NODES.keys())
        result: Dict[str, int] = {}
        for i, name in enumerate(names):
            try:
                result[name] = int(lines[i]) if i < len(lines) else 0
            except (ValueError, IndexError):
                result[name] = 0
        return result

    def read_power_mw(self, dt: float = 1.0) -> Dict[str, float]:
        """Read power in mW via powercap energy counter differential."""
        e1 = self.read_energy_uj()
        _time.sleep(dt)
        e2 = self.read_energy_uj()
        result: Dict[str, float] = {}
        for key in e1:
            delta = e2[key] - e1[key]
            if delta < 0:
                delta += 1 << 64
            result[f"{key}_mw"] = delta / (dt * 1000.0)
        result["total_mw"] = sum(result.values())
        return result

