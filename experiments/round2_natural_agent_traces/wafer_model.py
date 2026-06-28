from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class WaferConfig:
    grid_n: int = 16
    region_sram_gb: float = 8.0
    link_bandwidth_GBps: float = 256.0
    prefill_tokens_per_ms: float = 900.0
    decode_tokens_per_ms: float = 25.0
    remote_stall_factor: float = 1.0
    replication_cost_factor: float = 1.0
    migration_cost_factor: float = 1.0
    role_prediction_accuracy: float = 0.9
    sram_pressure_penalty: float = 0.15
    hotspot_penalty: float = 0.15

    @classmethod
    def from_dict(cls, wafer: dict[str, Any], grid_n: int | None = None) -> "WaferConfig":
        def scalar(name: str, default: float) -> float:
            v = wafer.get(name, default)
            if isinstance(v, list):
                return float(v[0])
            return float(v)

        return cls(
            grid_n=int(grid_n or (wafer.get("grid_size", [16])[0] if isinstance(wafer.get("grid_size"), list) else wafer.get("grid_size", 16))),
            region_sram_gb=scalar("region_sram_gb", 8),
            link_bandwidth_GBps=scalar("link_bandwidth_GBps", 256),
            prefill_tokens_per_ms=scalar("prefill_tokens_per_ms", 900),
            decode_tokens_per_ms=scalar("decode_tokens_per_ms", 25),
            remote_stall_factor=scalar("remote_stall_factor", 1.0),
            replication_cost_factor=scalar("replication_cost_factor", 1.0),
            migration_cost_factor=scalar("migration_cost_factor", 1.0),
            role_prediction_accuracy=scalar("role_prediction_accuracy", 0.9),
            sram_pressure_penalty=scalar("sram_pressure_penalty", 0.15),
            hotspot_penalty=scalar("hotspot_penalty", 0.15),
        )

    @property
    def region_sram_bytes(self) -> float:
        return self.region_sram_gb * (1024**3)

    @property
    def link_bandwidth_bytes_per_ms(self) -> float:
        return self.link_bandwidth_GBps * (1024**3) / 1000.0


def dist(a: tuple[int, int], b: tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def clamp(region: tuple[int, int], n: int) -> tuple[int, int]:
    return (max(0, min(n - 1, region[0])), max(0, min(n - 1, region[1])))


def path_links(a: tuple[int, int], b: tuple[int, int]) -> list[tuple[tuple[int, int], tuple[int, int]]]:
    links = []
    x, y = a
    bx, by = b
    step = 1 if bx >= x else -1
    while x != bx:
        nxt = (x + step, y)
        links.append(((x, y), nxt))
        x += step
    step = 1 if by >= y else -1
    while y != by:
        nxt = (x, y + step)
        links.append(((x, y), nxt))
        y += step
    return links


def role_offsets() -> dict[str, tuple[int, int]]:
    return {
        "planner": (0, 0),
        "docker": (0, 1),
        "searcher": (-1, 0),
        "coder": (0, 1),
        "tester": (1, 0),
        "reviewer": (0, -1),
        "summarizer": (-1, -1),
    }
