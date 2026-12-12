"""Frozen detectors and timed association for the optional comparison."""

import time

import debris_model as dm
import floor_policy
import generate_scenes
import target_tracking as tracking
import train_debris
import train_family
from localio import np

CLOCK = time.perf_counter_ns


def procedural(n, plan, pin, info):
    """Match total training views, row budget, miner and tune allocation."""
    rows = train_debris.plans(False)["train"]
    xs, ys, provenance = [], [], []
    for i, p in enumerate(rows[: n + 2000]):
        scene = generate_scenes.render(p)
        w = dm.Windows(scene.image)
        boxes = w.proposals() + train_debris.truth_boxes(
            scene,
            np.random.default_rng(train_family.SEED + (i if i < n else i - n) + 1),
        )
        xs.append(w.features(boxes))
        ys.append(train_debris.targets(scene, boxes))
        provenance.extend([("base", i)] * len(boxes))
    for count in (500, 2000):
        x, y = (np.vstack(a[: n + count]) for a in (xs, ys))
        forests = [
            train_family.fit(x, y[:, col], provenance, count, col)[0]
            for col in range(2)
        ]
        model = dm.Model(forests, floor_policy.THRESHOLDS)
        train_family.tune(model, plan, pin, info)
        yield count, model


def grid(image):
    h, w = image.shape[:2]
    for j in range(6):
        for i in range(10):
            x, y = int((i + 0.5) * w / 10), int((j + 4.5) * h / 10)
            a, b = min(24, x, w - x - 1), min(12, y, h - y - 1)
            yield [x - a, y - b, x + a + 1, y + b + 1]


def spatial(image, ref):
    for box in grid(image):
        similarity = float((ref.templates @ tracking.layout(image, box)).max())
        yield dict(
            box=box,
            photo=similarity,
            layout=similarity,
            signature_ok=similarity >= 0.70,
            patch=None,
        )


class TimedMatcher(tracking.Matcher):
    def __init__(self, arm, model, ref):
        self.spatial = arm.startswith("grid")
        self.link = arm != "grid_off"
        super().__init__("original" if model is None else "trained_both", ref, model)

    def match(self, image):
        self.costs = {}
        begin = CLOCK()
        rows = list(
            spatial(image, self.ref)
            if self.spatial
            else tracking.proposals(image, self.ref, self.scale)
        )
        now = CLOCK()
        self.costs["proposal"] = now - begin
        raw = tracking.classify(image, rows, self.model) if self.model else None
        scored = CLOCK()
        self.costs["scoring"] = scored - now
        if not self.link:
            self.reset()
        ranked = tracking.rank(rows, self.scale, self.model, self.ref)
        now = CLOCK()
        self.costs["ranking"] = now - scored
        result = self.associate(image, rows, raw, ranked)
        self.costs["association"] = CLOCK() - now
        # The fresh-1 "tracking" stage keeps ranking and association together.
        self.costs["tracking"] = self.costs["ranking"] + self.costs["association"]
        return result
