"""Offline suggestions from independent scores and two fresh observations."""

from dataclasses import dataclass

import debris_model
from localio import STEP
from replay import MAX_AGE

# Frozen raw thresholds from DEBRIS_RESULTS.md. The review gate in
# debris_model.suggest separately rejects weak evidence of either class.
THRESHOLDS = (52 / debris_model.TREES, 31 / debris_model.TREES)
HOLD = "hold for review"
VACUUM = "vacuum candidate"
MOP = "mop candidate"
CLEAN = "no action"


@dataclass(frozen=True)
class Prediction:
    loose: float | None = None
    mark: float | None = None

    def raw(self):
        def label(score, threshold):
            if score is None or not 0 <= score <= 1:
                return "unknown"
            return "present" if score >= threshold else "absent"

        return {
            name: {"label": label(score, threshold), "score": score}
            for name, score, threshold in zip(
                debris_model.CLASSES, (self.loose, self.mark), THRESHOLDS, strict=True
            )
        }

    def candidate(self, surface):
        if self.loose is None or self.mark is None:
            return "hold"
        return debris_model.suggest(
            (self.loose, self.mark), THRESHOLDS, surface=surface
        )[0]


@dataclass(frozen=True)
class Observation:
    floor: dict
    prediction: Prediction
    age_ns: int
    identity: str | None = None
    independently_clear: bool = False
    surface: str = "unknown"
    compatible: str = "unknown"
    source: str = "unknown"
    possible_liquid: str = "unknown"
    ambiguous: bool = True

    def mode(self):
        floor = self.floor
        sample = floor["sample"]
        age = sample["tick_ns"] - sample["receipt_ns"]
        if (
            self.ambiguous is not False
            or self.independently_clear is not True
            or self.surface != "hard"
            or self.compatible != "yes"
            or self.source not in {"owner", "manufacturer", "records"}
            or self.possible_liquid != "no"
            or floor["model_problem"] is not None
            or floor["conflict"]
            or not floor["supported"]
            or not 0 <= age <= self.age_ns <= MAX_AGE
        ):
            return HOLD
        mode = self.prediction.candidate(self.surface)
        if mode == "none" and floor["reasons"] == ["no_match"] and not floor["target"]:
            return CLEAN
        if not self.identity or not floor["eligible"] or not floor["target"]:
            return HOLD
        return {"vacuum": VACUUM, "mop": MOP}.get(mode, HOLD)


def suggest(first, second, *, stable=False):
    """A mode cannot authorize anything. A no-action result never has an outline."""
    a, b = (o.floor["sample"] for o in (first, second))
    mode = second.mode()
    if (
        any(a[k] != b[k] for k in ("version", "window", "width", "height"))
        or b["tick_ns"] - a["tick_ns"] != STEP
        or a["frame"] >= b["frame"]
        or a["receipt_ns"] >= b["receipt_ns"]
        or a["number"] == b["number"]
        or first.mode() != mode
        or first.identity != second.identity
        or (mode != CLEAN and stable is not True)
    ):
        mode = HOLD
    return {
        "raw": [o.prediction.raw() for o in (first, second)],
        "suggestion": mode,
        "outline": second.floor["target"] if mode in (MOP, VACUUM) else None,
        "motion_authorized": False,
    }
