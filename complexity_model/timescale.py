from dataclasses import dataclass

import numpy as np

SECONDS_PER_MINUTE = np.float32(60.0)


@dataclass(frozen=True)
class BpmChange:
    beat: float
    bpm: float


class Timescale:
    def __init__(self, bpm: float, changes: list[BpmChange]):
        self._bpm = np.float32(bpm)
        ordered = sorted(changes, key=lambda c: c.beat)
        self._scale = [(np.float32(c.beat), self._bpm / np.float32(c.bpm)) for c in ordered]

    def to_seconds(self, beat: float) -> float:
        remaining = np.float32(beat)
        scaled = np.float32(0.0)
        for time, scale in reversed(self._scale):
            if remaining > time:
                scaled += (remaining - time) * scale
                remaining = time
        return float((remaining + scaled) / self._bpm * SECONDS_PER_MINUTE)
