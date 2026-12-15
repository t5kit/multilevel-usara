"""Timing helpers. Wall-clock time is measured after device synchronization."""

from __future__ import annotations

import time

import torch


def synchronize(device: torch.device | str) -> None:
    """Wait for queued work on ``device`` to finish (no-op on CPU)."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


class Stopwatch:
    """Accumulating stopwatch that synchronizes the device at start and stop.

    Used to time the algorithms only: the clock is stopped while objective values and
    SNR are recorded.
    """

    def __init__(self, device: torch.device | str):
        self.device = device
        self.elapsed = 0.0
        self._t0: float | None = None

    def start(self) -> None:
        synchronize(self.device)
        self._t0 = time.perf_counter()

    def stop(self) -> float:
        if self._t0 is None:
            raise RuntimeError("Stopwatch.stop() called before start()")
        synchronize(self.device)
        self.elapsed += time.perf_counter() - self._t0
        self._t0 = None
        return self.elapsed
