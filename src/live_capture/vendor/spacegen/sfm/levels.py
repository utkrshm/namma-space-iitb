"""Floor levels from the phone's vertical motion: no capture-specific times or heights.

Input: per keyframe, timestamp [s] and the tracker's gravity-aligned height [m]. Only
short-term changes of that height are used, so a tracker whose absolute position has
drifted (ARCore after "tracking lost") still works.

Output: per keyframe a level id (>= 0 while walking on one level, -1 while climbing or
descending) and the estimated height of every level. A solver should treat each level's
height as unknown; the estimate only decides which stretches share a level.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LevelConfig:
    max_step_m: float = 0.12  # larger jumps between keyframes are tracker glitches
    window_s: float = 6.0  # vertical speed is measured over this long
    min_speed_m_s: float = 0.07  # faster than this counts as climbing
    min_climb_m: float = 0.35  # smaller net changes are the hand moving, not stairs
    same_level_m: float = 0.3  # stretches this close share a level
    min_level_s: float = 5.0  # shorter stretches get no level


def detect_levels(times, heights, config: LevelConfig | None = None):
    """Return ``(level_of_frame, level_heights, relative_height)``."""
    config = config or LevelConfig()
    times, heights = np.asarray(times, float), np.asarray(heights, float)

    steps = np.diff(heights)
    steps[(np.abs(steps) > config.max_step_m) | (np.diff(times) > 3.0)] = 0.0
    relative = np.r_[0.0, np.cumsum(steps)]

    half = config.window_s / 2
    before = np.interp(times - half, times, relative)
    after = np.interp(times + half, times, relative)
    moving = np.abs(after - before) / config.window_s > config.min_speed_m_s

    climbing = np.zeros(len(times), bool)
    for start, stop in _runs(moving):
        low, high = max(start - 1, 0), min(stop, len(times) - 1)
        if abs(relative[high] - relative[low]) >= config.min_climb_m:
            climbing[start:stop] = True

    # Walk the stretches in capture order; a level's height moves only when a climb does,
    # so slow tracker drift on flat ground does not create new levels.
    level = np.full(len(times), -1)
    centres: list[float] = []
    weights: list[float] = []
    current, previous_end = 0.0, None

    for start, stop in _runs(~climbing):
        if previous_end is not None:
            current += relative[start] - relative[previous_end]
        previous_end = stop - 1
        duration = times[stop - 1] - times[start]
        if duration < config.min_level_s:
            continue

        distance = [abs(current - c) for c in centres]
        if distance and min(distance) <= config.same_level_m:
            index = int(np.argmin(distance))
            current = centres[index]  # snap, so climb errors do not accumulate
            weights[index] += duration
        else:
            index = len(centres)
            centres.append(current)
            weights.append(duration)
        level[start:stop] = index

    return level, np.array(centres), relative


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(int)))
    return list(zip(edges[::2], edges[1::2]))
