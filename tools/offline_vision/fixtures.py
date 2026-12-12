"""Generated JPEG test inputs and a separate hypothetical state trace."""

import argparse

from localio import STEP, cv, np, run_dir, write_json
from simulate import SUCCESS, simulate


def scene(kind="dry", i=0):
    rng = np.random.default_rng(45)
    gray = rng.integers(165, 173, (360, 640), dtype=np.uint8)
    img = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    if kind != "floor":
        for y in range(216, 232, 5):
            for x in range(276, 358, 6):
                u, v = rng.integers(0, 2, 2)
                if kind != "scattered" or x % 24 == 0 and y == 216:
                    cv.circle(
                        img, (x + int(u) + 2 * i, y + int(v)), 1, (65, 82, 94), -1
                    )
    if kind == "cable":
        cv.line(img, (190, 315), (440, 277), (40, 40, 40), 2)
    if kind == "wet":
        cv.ellipse(img, (325, 285), (44, 12), 0, 0, 360, (252, 252, 252), -1)
    if kind == "occluded":
        cv.rectangle(img, (340, 185), (377, 273), (65, 65, 65), -1)
    if kind == "boundary":
        cv.rectangle(img, (369, 165), (380, 325), (82, 80, 72), -1)
    if kind == "solid":
        cv.rectangle(img, (288, 268), (345, 320), (62, 94, 160), -1)
    if kind == "ambiguous":
        img[207:240, 425:530] = img[207:240, 265:370]
    return img


def jpeg(img):
    return cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def generate(out):
    with run_dir(out) as root:
        (root / "reference.jpg").write_bytes(jpeg(scene()))
        with (
            (root / "movie.mjpg").open("xb") as f,
            (root / "index.tsv").open("x") as idx,
        ):
            for i, kind in enumerate(
                [
                    "floor",
                    "dry",
                    "dry",
                    "cable",
                    "wet",
                    "occluded",
                    "solid",
                    "boundary",
                    "ambiguous",
                    "scattered",
                    "floor",
                ]
            ):
                data = jpeg(scene(kind, i % 3))
                print(i * STEP, f.tell(), len(data), sep="\t", file=idx)
                f.write(data)
        write_json(root / "hypothetical.json", simulate(SUCCESS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out")
    generate(parser.parse_args().out)
