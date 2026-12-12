"""Pure hypothetical trace. No replay input can enter this simulation."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Evidence:
    stage: str
    second: int
    mode: str
    fresh: bool = True
    video: bool = True
    connected: bool = True
    restarted: bool = False
    requests: int = 0
    stopped: bool = False
    moving: bool = False
    clear: bool = False
    verified: bool = False


SUCCESS = (
    Evidence("approach", 0, "approach", moving=True),
    Evidence("pause", 1, "paused"),
    Evidence("confirm", 2, "paused", stopped=True),
    Evidence("recheck", 3, "paused", stopped=True, clear=True),
    Evidence("small_clean", 4, "spot", requests=1, clear=True, moving=True),
    Evidence("verify", 5, "spot", requests=1, stopped=True, verified=True),
    Evidence("dock", 6, "return", requests=1, moving=True),
)


def simulate(events):
    trace = []
    previous = -1
    for i in range(len(SUCCESS) + 1):
        e = events[i] if i < len(events) else None
        if i == len(SUCCESS) and e is None:
            break
        valid = False
        if e and i < len(SUCCESS):
            expected = SUCCESS[i]
            valid = 0 < e.second - previous <= 2 and all(
                getattr(e, k) == v for k, v in asdict(expected).items() if k != "second"
            )
        trace.append(
            {
                "synthetic": True,
                "state": e.stage if valid else "hold",
                "evidence": asdict(e) if e else None,
                "motion_authorized": False,
            }
        )
        if not valid:
            break
        previous = e.second
    return trace
