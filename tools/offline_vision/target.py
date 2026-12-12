"""Dark speck clusters on lighter ground. No distance inference."""

from dataclasses import dataclass

from localio import cv, np


@dataclass
class Patch:
    box: list
    signature: np.ndarray
    strength: float


def center(box):
    x, y, r, b = box
    return ((x + r) // 2, (y + b) // 2)


def candidates(image, photo=False):
    h, w = image.shape[:2]
    top = 0 if photo else int(h * 0.45)
    a = image[top:]
    gray = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    floor = cv.medianBlur(gray, 9)
    dark = cv.subtract(floor, gray)
    light = cv.subtract(gray, floor)
    _, labels, stats, _ = cv.connectedComponentsWithStats((dark >= 10).astype("uint8"))
    widths, heights, areas = stats[:, 2:].T
    valid = (
        (areas >= 2)
        & (areas <= 85)
        & (widths <= 15)
        & (heights <= 12)
        & (widths <= 4 * heights)
        & (heights <= 3 * widths)
    )
    valid[0] = False
    dots = valid[labels].astype("uint8")
    patches = []
    for width, height in ((48, 16), (88, 24), (144, 38)):
        counts = cv.boxFilter(
            dots,
            cv.CV_32F,
            (width, height),
            normalize=False,
            borderType=cv.BORDER_CONSTANT,
        )
        peaks = (counts >= width * height * 0.035) & (
            counts == cv.dilate(counts, np.ones((height, width), np.uint8))
        )
        ys, xs = np.nonzero(peaks)
        accepted = []
        for i in np.argsort(-counts[ys, xs])[:300]:
            x, y = int(xs[i]), int(ys[i])
            if any(
                abs(x - u) < width // 2 and abs(y - v) < height // 2
                for u, v in accepted
            ):
                continue
            x0, y0 = x - width // 2, y - height // 2
            if min(x0, y0) < 0 or x0 + width > w or y0 + height > len(a):
                continue
            cut = np.s_[y0 : y0 + height, x0 : x0 + width]
            mask = dots[cut].astype(bool)
            ids = np.unique(labels[cut][mask])
            if len(ids) < 6:
                continue
            accepted.append((x, y))
            bg = ~mask
            if bg.mean() < 0.4:
                continue
            delta = a[cut][bg].mean(0) - a[cut][mask].mean(0)
            density = mask.mean()
            shape = np.median(widths[ids] / heights[ids])
            texture = np.mean(dark[cut][mask])
            bright = (light[cut] >= 14).mean()
            sig = np.array(
                [
                    delta[2] - delta[0],
                    delta[1] - delta[0],
                    texture,
                    density,
                    shape,
                    bright,
                ]
            )
            strength = (
                min(1, len(ids) / 14)
                * min(1, density / 0.105)
                * np.exp(-9 * bright - max(0, gray[cut][bg].std() - 10) / 30)
            )
            patches.append(
                Patch(
                    [x0, y0 + top, x0 + width, y0 + top + height], sig, float(strength)
                )
            )
            if len(accepted) >= 10:
                break
    return patches


def reference(img, crop=None):
    if crop:
        x, y, r, b = crop
        if not (0 <= x < r <= img.shape[1] and 0 <= y < b <= img.shape[0]):
            raise ValueError("crop")
        img = img[y:b, x:r]
    scale = min(1, 960 / max(img.shape[:2]))
    p = candidates(
        cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA), True
    )
    if not p:
        raise ValueError("no usable specks")
    return np.median(
        [v.signature for v in sorted(p, key=lambda v: -v.strength)[:8]], axis=0
    )


def locate(patches, ref):
    ranked = []
    for p in patches:
        score = p.strength
        if ref is not None:
            error = np.abs(p.signature - ref) / [12, 10, 30, 0.12, 0.7, 0.1]
            score *= np.exp(0.55 * (0.65 - error.mean()))
        ranked.append((float(score), p.box))
    if not ranked:
        return None, 0.0, "no_match"
    ranked.sort(reverse=True)
    score, box = ranked[0]
    if score < 0.60:
        return None, score, "weak"
    x, y = center(box)
    for other, region in ranked[1:]:
        u, v = center(region)
        if other > score * 0.94 and (
            abs(x - u) > max(60, box[2] - box[0]) or abs(y - v) > 40
        ):
            return None, score, "ambiguous"
    return box, score, None


class Track:
    def __init__(self):
        self.box = None
        self.count = 0
        self.clear = False

    def update(self, box, shape):
        old = self.box
        if box is None:
            self.__init__()
            return 0, False, None
        x, y = center(box)
        w = box[2] - box[0]
        h = box[3] - box[1]
        H, W = shape[:2]
        if min(box[0], box[1], W - box[2], H - box[3]) < 4:
            self.__init__()
            return 0, False, "partial"
        if old:
            a, b = center(old)
            prev = old[2] - old[0]
            if (
                abs(x - a) > max(W * 0.085, prev)
                or abs(y - b) > max(H * 0.08, h)
                or not 0.45 <= w / prev <= 2.5
            ):
                self.box = box
                self.count = 1
                return 1, False, "discontinuity"
        self.box = box
        self.count += 1
        return self.count, self.count == 2, None
