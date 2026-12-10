#!/usr/bin/env python3
"""High-frequency GPU power monitor for remote experiments."""

from __future__ import annotations

import json
import threading
import time
from typing import Dict, List

try:
    import pynvml

    HAS_NVML = True
except ImportError:
    HAS_NVML = False


class EnergyMonitor:
    def __init__(self, sample_rate_ms: int = 10):
        self.sample_rate = max(sample_rate_ms, 1) / 1000.0
        self.running = False
        self.data: List[Dict[str, float]] = []
        self.events: List[Dict[str, float]] = []
        self.lock = threading.Lock()
        self.gpu_handles = []

        if HAS_NVML:
            try:
                pynvml.nvmlInit()
                for idx in range(pynvml.nvmlDeviceGetCount()):
                    self.gpu_handles.append(pynvml.nvmlDeviceGetHandleByIndex(idx))
                print(f"Initialized NVML for {len(self.gpu_handles)} GPUs.", flush=True)
            except Exception as exc:  # pragma: no cover
                print(f"NVML init failed: {exc}", flush=True)
                self.gpu_handles = []

    def _sample(self) -> None:
        while self.running:
            ts = time.time()
            gpu_powers = []
            if HAS_NVML and self.gpu_handles:
                for handle in self.gpu_handles:
                    try:
                        # NVML reports milliwatts.
                        gpu_powers.append(pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0)
                    except Exception:
                        gpu_powers.append(0.0)

            with self.lock:
                self.data.append(
                    {
                        "timestamp": ts,
                        "gpu_powers": gpu_powers,
                        "total_gpu_power": float(sum(gpu_powers)),
                    }
                )
            time.sleep(self.sample_rate)

    def start(self) -> None:
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        if not self.running:
            return
        self.running = False
        if hasattr(self, "thread"):
            self.thread.join(timeout=5)

    def tag_event(self, name: str) -> None:
        with self.lock:
            self.events.append({"timestamp": time.time(), "event": name})

    def integrate_joules(self, start_ts: float, end_ts: float) -> float:
        with self.lock:
            points = [d for d in self.data if start_ts <= d["timestamp"] <= end_ts]

        if len(points) < 2:
            return 0.0

        joules = 0.0
        for i in range(1, len(points)):
            p0 = points[i - 1]["total_gpu_power"]
            p1 = points[i]["total_gpu_power"]
            dt = points[i]["timestamp"] - points[i - 1]["timestamp"]
            joules += ((p0 + p1) / 2.0) * dt
        return float(joules)

    def get_summary(self) -> Dict[str, float]:
        with self.lock:
            points = list(self.data)

        if len(points) < 2:
            return {
                "total_joules": 0.0,
                "avg_power_watts": 0.0,
                "max_power_watts": 0.0,
                "duration_seconds": 0.0,
                "sample_count": len(points),
                "is_cloud_restricted": not HAS_NVML or not self.gpu_handles,
            }

        total_joules = 0.0
        for i in range(1, len(points)):
            p0 = points[i - 1]["total_gpu_power"]
            p1 = points[i]["total_gpu_power"]
            dt = points[i]["timestamp"] - points[i - 1]["timestamp"]
            total_joules += ((p0 + p1) / 2.0) * dt

        avg_power = sum(d["total_gpu_power"] for d in points) / len(points)
        max_power = max(d["total_gpu_power"] for d in points)
        duration = points[-1]["timestamp"] - points[0]["timestamp"]

        return {
            "total_joules": float(total_joules),
            "avg_power_watts": float(avg_power),
            "max_power_watts": float(max_power),
            "duration_seconds": float(duration),
            "sample_count": len(points),
            "is_cloud_restricted": not HAS_NVML or not self.gpu_handles,
        }

    def save(self, path: str) -> None:
        with self.lock:
            payload = {"telemetry": self.data, "events": self.events}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    def __del__(self) -> None:  # pragma: no cover
        try:
            self.stop()
            if HAS_NVML:
                pynvml.nvmlShutdown()
        except Exception:
            pass
