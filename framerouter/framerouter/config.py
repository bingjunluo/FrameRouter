"""Configuration objects for FrameRouter."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BudgetConfig:
    """Low/mid/high frame budgets used by FrameRouter."""

    low_frames: int = 48
    mid_frames: int = 64
    high_frames: int = 96
    high_route_fraction: float = 550.0 / 3200.0

    def high_route_count(self, total: int) -> int:
        count = round(total * self.high_route_fraction)
        return max(1, count) if total > 0 else 0

    def low_route_count(self, total: int) -> int:
        high_count = self.high_route_count(total)
        numerator = high_count * (self.high_frames - self.mid_frames)
        denominator = self.mid_frames - self.low_frames
        if numerator % denominator != 0:
            raise ValueError("Frame budgets do not produce an integer low-route count.")
        return numerator // denominator

    def mean_frames(self, total: int) -> float:
        low_count = self.low_route_count(total)
        high_count = self.high_route_count(total)
        mid_count = total - low_count - high_count
        if mid_count < 0:
            raise ValueError("Route counts exceed dataset size.")
        total_frames = (
            low_count * self.low_frames
            + mid_count * self.mid_frames
            + high_count * self.high_frames
        )
        return total_frames / total


@dataclass(frozen=True)
class RunConfig:
    """Runtime settings shared by parser and answer policy calls."""

    model: str
    parser_model: str
    base_url: str
    api_key: str
    temperature: float = 0.0
    timeout: int = 300
    concurrency: int = 8
