"""Seeded, procedural floor scenes. No inputs, files or camera required."""

from dataclasses import dataclass
from hashlib import sha256

from localio import cv, np

W, H = 256, 160
KINDS = (
    "clean",
    "knots",
    "seam",
    "chips",
    "shadow",
    "cluster",
    "scatter",
    "footprint",
    "streak",
    "smudge",
    "over",
    "beside",
    "obstacle",
    "near",
    "behind",
    "blocked_mark",
    "glare",
    "liquid",
    "ambiguous",
    "rug",
    "unknown",
    "incompatible",
    "rug_mark",
    "unknown_loose",
    "faint",
)
# Independent banks of procedural materials, object silhouettes and camera poses.
BANKS = {
    "train": (
        6000,
        ("pine", "slate", "oak"),
        ("round", "square", "taper"),
        ("level", "left", "right"),
    ),
    "tune": (1000, ("ash", "ceramic"), ("bell", "oval"), ("high", "low")),
    "test": (1000, ("bamboo", "granite"), ("flared", "angled"), ("tilt", "wide")),
}
GRAIN = {"pine": 10, "oak": 16, "ash": 13, "bamboo": 7}
POSE = {
    "level": (0, 46),
    "left": (-15, 49),
    "right": (15, 50),
    "high": (3, 40),
    "low": (-5, 55),
    "tilt": (-10, 44),
    "wide": (10, 53),
}
ASPECT = {
    "round": 1.0,
    "square": 0.9,
    "taper": 0.75,
    "bell": 1.15,
    "oval": 0.8,
    "flared": 1.3,
    "angled": 0.95,
}
OBJECTS = ("bag", "shoe", "leg", "cable")
ABSENT, VISIBLE, UNCERTAIN = 0, 1, -1


@dataclass(frozen=True)
class Plan:
    split: str
    seed: int
    kind: str
    texture: str
    asset: str
    pose: str
    obstacle: str


def manifest():
    rows = []
    rng = np.random.default_rng(21419)
    for split, (n, tex, assets, poses) in BANKS.items():
        for i in range(n):
            kind = KINDS[i % len(KINDS)]
            obstacle = (
                OBJECTS[(i // len(KINDS)) % 4]
                if kind in ("obstacle", "near", "behind", "blocked_mark")
                else ""
            )
            rows.append(
                Plan(
                    split,
                    210000 + i + len(rows) * 10,
                    kind,
                    str(rng.choice(tex)),
                    str(rng.choice(assets)),
                    str(rng.choice(poses)),
                    obstacle,
                )
            )
    validate(rows)
    return rows


def validate(rows):
    seeds = set()
    for row in rows:
        _, textures, assets, poses = BANKS[row.split]
        if (
            row.seed in seeds
            or row.kind not in KINDS
            or row.texture not in textures
            or row.asset not in assets
            or row.pose not in poses
        ):
            raise ValueError("duplicate seed or invalid family")
        seeds.add(row.seed)
    for column in (1, 2, 3):
        names = [f for bank in BANKS.values() for f in bank[column]]
        if len(names) != len(set(names)):
            raise ValueError("shared family")


def fingerprint(image, split, seen):
    key = sha256(image.tobytes()).hexdigest()
    if seen.setdefault(key, split) != split:
        raise ValueError("cross-split duplicate")
    return key


@dataclass
class Scene:
    image: np.ndarray
    visible: tuple
    conflict: np.ndarray
    floor: np.ndarray
    unknown: np.ndarray
    surface: str
    veto: str

    def labels(self, box=(0, 0, W, H)):
        x, y, r, b = box
        if not (0 <= x < r <= W and 0 <= y < b <= H):
            raise ValueError("box")
        cut = np.s_[y:b, x:r]
        unsure = self.unknown[cut].any() or not self.floor[cut].any()
        return tuple(
            VISIBLE if m[cut].any() else UNCERTAIN if unsure else ABSENT
            for m in self.visible
        )


def project(masks, matrix):
    """Far to near. Remove occluded pixels before deciding visibility."""
    mark, loose, conflict, unknown, support = [
        cv.warpPerspective(m, matrix, (W, H), flags=cv.INTER_NEAREST) for m in masks
    ]
    unknown |= conflict & (loose | mark)
    blocked = conflict | unknown
    floor = support & ~blocked
    loose &= floor
    mark &= floor & ~loose
    for m, minimum in ((loose, 5), (mark, 22)):
        if 0 < cv.countNonZero(m) < minimum:
            unknown |= m
            floor &= ~m
            m.fill(0)
    return (loose, mark), conflict, floor, unknown


def blank():
    return np.zeros((H, W), np.uint8)


def background(p, rng):
    y, x = np.mgrid[:H, :W].astype(np.float32)
    value = (
        rng.uniform(128, 211)
        + x * rng.uniform(-0.13, 0.13)
        + y * rng.uniform(-0.2, 0.2)
    )
    grain = GRAIN.get(p.texture)
    noise = rng.normal(size=(H, W)).astype(np.float32)
    if grain:
        value += (
            5 * np.cos((y + 3 * np.sin(x / 50)) * 6.28 / grain)
            + cv.blur(noise, (23, 1)) * 13
        )
    else:
        scale = {"slate": 5, "ceramic": 19, "granite": 3}[p.texture]
        value += cv.resize(
            rng.normal(0, 3, (H // scale, W // scale)).astype(np.float32),
            (W, H),
            interpolation=cv.INTER_CUBIC,
        )
    value += noise * rng.uniform(1, 5)
    if p.kind.startswith("rug"):
        value += 10 * np.sin(x * 2) * np.cos(y * 1.8)
    for _ in range(int(rng.integers(1, 5))):
        cx, cy = map(int, rng.integers((0, 0), (W, H)))
        if rng.random() < 0.5:
            cv.line(value, (cx, 0), (cx + 3, H), float(value.mean() - 16), 1)
        else:
            cv.line(value, (0, cy), (W, cy), float(value.mean() - 17), 1)
    shadow = blank()
    cv.ellipse(
        shadow,
        (int(rng.integers(W)), int(rng.integers(H))),
        (96, 24),
        float(rng.uniform(-40, 40)),
        0,
        360,
        1,
        -1,
    )
    value -= cv.blur(shadow.astype(np.float32), (21, 21)) * rng.uniform(6, 28)
    value += rng.uniform(5, 24) * np.exp(
        -((x - rng.integers(W)) ** 2 + (y - rng.integers(H)) ** 2) / 1600
    )
    return value[:, :, None] + np.float32([rng.uniform(-22, 7), 0, rng.uniform(-6, 20)])


def obstacle(mask, name, x, y, asset):
    w = int(19 * ASPECT[asset])
    if name == "cable":
        points = [(i, int(y + 10 * np.sin((i - x) / w))) for i in range(W)]
        cv.polylines(mask, [np.int32(points)], False, 1, max(3, w // 4))
    elif name == "shoe":
        cv.ellipse(mask, (x, y), (2 * w, 15), w - 25, 0, 360, 1, -1)
    elif name == "bag":
        cv.rectangle(mask, (x - w, y - 40), (x + w, y + 8), 1, -1)
        cv.circle(mask, (x, y - 42), w // 2, 1, 4)
    elif name == "leg":
        cv.fillConvexPoly(
            mask,
            np.int32([(x - 10, 0), (x + 10, 0), (x + w // 2, y), (x - w // 2, y)]),
            1,
        )


def render(p, variant="base"):
    if variant not in ("base", "pair", "motion"):
        raise ValueError("variant")
    bg_rng, place, style, camera = [
        np.random.default_rng(s) for s in np.random.SeedSequence(p.seed).spawn(4)
    ]
    a = background(p, bg_rng)
    k = p.kind
    x, y = map(int, place.integers((39, 56), (W - 39, H - 25)))
    if place.random() < 0.07:
        x = int(place.choice([13, W - 14]))
    surface = {
        "unknown": "unknown",
        "unknown_loose": "unknown",
        "rug": "rug",
        "rug_mark": "rug",
        "incompatible": "incompatible",
    }.get(k, "hard")
    mark, loose, block, unknown = [blank() for _ in range(4)]
    # Negative controls and unverified material.
    decor = blank()
    if k == "knots":
        for i in range(6):
            cv.ellipse(decor, (x + i, y), (6 + i * 3, 3 + i), 8, 0, 360, 1, 1)
    elif k == "chips":
        for dx, dy in style.normal(0, [18, 9], (38, 2)).astype(int):
            cv.line(decor, (x + dx, y + dy), (x + dx + 4, y + dy + 1), 1, 2)
    elif k == "seam":
        cv.line(decor, (0, y), (W, y + 6), 1, 3)
    elif k == "shadow":
        cv.ellipse(decor, (x, y), (43, 15), -13, 0, 360, 1, -1)
    a -= cv.GaussianBlur(decor.astype(np.float32), (0, 0), 3 if k == "shadow" else 0.5)[
        :, :, None
    ] * style.uniform(24, 72)
    if k in ("liquid", "glare", "ambiguous"):
        cv.ellipse(unknown, (x, y), (33, 18), -8, 0, 360, 1, -1)
        a[unknown > 0] += 75 if k == "glare" else -30
        if k != "ambiguous":
            cv.ellipse(a, (x, y), (30, 15), -8, 180, 320, (246, 249, 252), 4)
    # A clean pair uses exactly the same background, camera and obstruction.
    scale = style.uniform(0.8, 1.2)
    if (
        k
        in (
            "footprint",
            "streak",
            "smudge",
            "over",
            "beside",
            "blocked_mark",
            "rug_mark",
            "faint",
        )
        and variant != "pair"
    ):
        kind = (
            k
            if k in ("footprint", "streak", "smudge")
            else style.choice(["footprint", "streak", "smudge"])
        )
        angle = float(style.uniform(-24, 24))
        if kind == "footprint":
            for i in range(-3, 4):
                cv.ellipse(
                    mark,
                    (x + 8 * i, y + int(i * angle / 7)),
                    (3, int(scale * (12 - abs(i)))),
                    angle,
                    0,
                    360,
                    1,
                    -1,
                )
        elif kind == "streak":
            for j in (-8, 0, 6):
                cv.ellipse(
                    mark,
                    (x, y + j),
                    (int(style.uniform(25, 40) * scale), 3),
                    angle,
                    0,
                    360,
                    1,
                    -1,
                )
        else:
            for dx, dy in style.integers(-9, 10, (6, 2)):
                cv.ellipse(
                    mark, (x + dx, y + dy), (int(19 * scale), 9), angle, 0, 360, 1, -1
                )
        opacity = cv.GaussianBlur(
            mark.astype(np.float32), (0, 0), float(style.uniform(0.6, 2.1))
        )
        mark = (opacity > 0.36).astype(np.uint8)
        contrast = style.uniform(12, 22) if k == "faint" else style.uniform(22, 54)
        a -= opacity[:, :, None] * np.float32(
            [contrast + style.uniform(3, 19), contrast, contrast - style.uniform(5, 19)]
        )
    if (
        k in ("cluster", "scatter", "near", "behind", "over", "beside", "unknown_loose")
        and variant != "pair"
    ):
        center = x if k != "beside" else x + (55 if x < W // 2 else -55)
        spread = 25 if k in ("scatter", "behind") else 14
        for dx, dy in style.normal(
            0, [spread, spread * 0.52], (int(style.integers(19, 39)), 2)
        ).astype(int):
            radius = int(style.choice([1, 2, 2, 3]) * scale + 0.5)
            axes = (max(1, round(radius * ASPECT[p.asset])), radius)
            pos = (center + dx, y + dy)
            color = style.uniform(29, 88)
            cv.ellipse(loose, pos, axes, 0, 0, 360, 1, -1)
            cv.ellipse(
                a,
                pos,
                axes,
                0,
                0,
                360,
                (color * 0.63, color, color + style.uniform(16, 52)),
                -1,
            )
    if p.obstacle:
        obstacle(block, p.obstacle, x + (45 if k == "near" else 9), y, p.asset)
        a -= cv.blur(block.astype(np.float32), (11, 11))[:, :, None] * 30
        a[block > 0] = bg_rng.uniform(20, 101, size=3)
    shift, top = POSE[p.pose]
    inset = int(camera.integers(30, 53))
    dest = np.float32(
        [[inset + shift, top], [W - inset + shift, top], [-14, H + 9], [W + 14, H + 9]]
    )
    if variant == "motion":
        dest += np.float32([6, -4])
    matrix = cv.getPerspectiveTransform(
        np.float32([[0, 0], [W, 0], [0, H], [W, H]]), dest
    )
    image = cv.warpPerspective(a, matrix, (W, H), borderMode=cv.BORDER_REFLECT)
    # Non-floor beyond the photographed plane.
    support = np.ones_like(block)
    exterior = cv.warpPerspective(support, matrix, (W, H), flags=cv.INTER_NEAREST) == 0
    image[exterior] = [100, 103, 107]
    if variant == "motion" or camera.random() < 0.16:
        image = cv.blur(image, (3, 1))
    image = cv.GaussianBlur(image, (3, 3), float(camera.uniform(0.3, 0.92)))
    ok, data = cv.imencode(
        ".jpg",
        image.clip(0, 255).astype(np.uint8),
        [cv.IMWRITE_JPEG_QUALITY, int(camera.integers(68, 99))],
    )
    if not ok:
        raise ValueError("compression")
    masks = project((mark, loose, block, unknown, support), matrix)
    veto = (
        k
        if unknown.any()
        else "occlusion"
        if k == "behind"
        else "hazard"
        if p.obstacle
        else "visibility"
        if masks[3].any()
        else ""
    )
    return Scene(cv.imdecode(data, cv.IMREAD_COLOR), *masks, surface, veto)
