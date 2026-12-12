"""Every public real-image source tried, with its access result on 2026-12-12.

Only entries with a `url` can be fetched, and only from the hosts listed for
them. Nothing here is downloaded at import time.
"""

from typing import NamedTuple
from urllib.parse import urlsplit

CHECKED = "2026-12-12"
ALLOWED = "allowed"
PERMISSION = "permission"
UNAVAILABLE = "unavailable"


class Source(NamedTuple):
    id: str
    name: str
    status: str
    license: str
    terms: str
    homepage: str
    url: str = ""
    filename: str = ""
    hosts: tuple = ()
    size: int = 0
    md5: str = ""
    sha256: str = ""
    drive_id: str = ""
    labels: str = ""
    viewpoint: str = ""
    citation: str = ""
    reason: str = ""


HD10K_DRIVE = "1HBkpmn9f-fprTxk8R75j7WS4eDw1mnlp"

SOURCES = {
    s.id: s
    for s in (
        Source(
            id="hd10k",
            name="HD10K (Gaussian Robotics, IROS 2022)",
            status=PERMISSION,
            license="none stated",
            terms=(
                "No license in the repository or on the project page. The person "
                "allowed local private non-commercial research use with "
                "attribution and no redistribution (U-hd10k-private-use). Never "
                "commit, mirror or share its images, labels or weights trained on "
                "it."
            ),
            homepage="https://github.com/gaussianopensource/dl_active_cleaning",
            url=f"https://drive.google.com/uc?export=download&id={HD10K_DRIVE}",
            filename="HD10K_IROS2022.zip",
            hosts=("drive.google.com", "drive.usercontent.google.com"),
            # Drive shows 768 MB and publishes no checksum. The Orchestrator
            # recorded these from the first fetch on 2026-12-12.
            size=805_048_975,
            sha256="6895532d7893006f7abf8698a0d3c41a803a761cf4e4cb46210849399a1384aa",
            drive_id=HD10K_DRIVE,
            labels=(
                "Solid waste (flyers, tickets) as normalized YOLO boxes on train "
                "key-frames; coffee and tea stains as RGB PNG masks with "
                "[255,0,0] liquid. Test scenes are labelled frame by frame at "
                "10 fps."
            ),
            viewpoint="Front RGB camera of a commercial mall cleaning robot.",
            citation=(
                "Yike Yun, Linjie Hou, Zijian Feng, Wei Jin, Yang Liu, Heng Wang, "
                "Ruonan He, Weitao Guo, Bo Han, Baoxing Qin and Jiaxin Li. A "
                "Deep-Learning-based System for Indoor Active Cleaning. IEEE/RSJ "
                "International Conference on Intelligent Robots and Systems "
                "(IROS), 2022."
            ),
        ),
        Source(
            id="taco",
            name="TACO (Trash Annotations in Context)",
            status=ALLOWED,
            license="CC BY 4.0 (record); per-image licenses vary",
            terms=(
                "Zenodo record 3587843 is CC BY 4.0. Per-image license strings: "
                "715 none, 466 'ODBL (c) OpenLitterMap & Contributors', 319 "
                "'CC'. The build keeps only the 785 images with an explicit "
                "ODbL or CC license unless --taco-all is passed. Attribute TACO "
                "when reporting."
            ),
            homepage="https://zenodo.org/records/3587843",
            url="https://zenodo.org/records/3587843/files/TACO.zip?download=1",
            filename="TACO.zip",
            hosts=("zenodo.org",),
            size=2_719_810_615,
            md5="e9149407d883e21a8d224feef8210920",
            # Recorded by the Orchestrator from the first fetch on 2026-12-12.
            sha256="51cd6b009cac1e94decf058e470b1fef64148f9c89923d96dcd54d4db61ceae9",
            labels="COCO JSON boxes and polygon masks of litter items.",
            viewpoint="Handheld, mostly outdoor litter photos.",
            citation=(
                "Pedro F. Proença and Pedro Simões. TACO: Trash Annotations in "
                "Context for Litter Detection. arXiv:2003.06975, 2020."
            ),
        ),
        Source(
            id="flobot",
            name="FLOBOT floor dirt subset (Lincoln / TU Wien)",
            status=UNAVAILABLE,
            license="CC BY-NC-SA 4.0",
            terms="No registration.",
            homepage="https://lcas.github.io/FLOBOT/",
            labels=(
                "One binary dirt mask mixing milk, juice and cola spills with "
                "cookie crumbs. The authors call it validation-only."
            ),
            viewpoint="Floor-facing Xtion at 0.72 m.",
            reason=(
                "The TU Wien share for the dirt subset returns 404. Only the "
                "lidar and depth people-detection data is live."
            ),
        ),
        Source(
            id="scirep2023",
            name="Vision-based dirt distribution mapping (Sci Rep 2023)",
            status=UNAVAILABLE,
            license="Article CC BY 4.0; data not licensed",
            terms='Data "available from the corresponding author on reasonable request".',
            homepage="https://www.nature.com/articles/s41598-023-38538-3",
            labels="Solid, liquid and stain classes for YOLOv5 (Ultralytics, AGPL).",
            viewpoint="Mixed: Canedo synthetic, ACIN and the authors' photos.",
            reason="Author request only. Not contacted. No code or weights.",
        ),
        Source(
            id="scirep2022",
            name="Selective floor cleaning (Sci Rep 2022)",
            status=UNAVAILABLE,
            license="Article CC BY 4.0; some images Bing-sourced",
            terms="Author request only.",
            homepage="https://www.nature.com/articles/s41598-022-19249-7",
            labels="SSD-MobileNetV2 detections.",
            viewpoint="Ceiling CCTV at about 7 ft and 45 degrees (wrong viewpoint).",
            reason="Author request only. No public data, code or weights.",
        ),
        Source(
            id="acin",
            name="ACIN floor dirt (TU Wien)",
            status=UNAVAILABLE,
            license="none stated",
            terms="none stated",
            homepage="",
            viewpoint="Floor-robot views.",
            reason="The original links return 404 or do not respond.",
        ),
        Source(
            id="ipa",
            name="IPA AutoPnP dirt detection (Fraunhofer IPA)",
            status=UNAVAILABLE,
            license="none stated",
            terms="none stated",
            homepage="",
            viewpoint="Floor-robot views.",
            reason="The original links return 404 or do not respond.",
        ),
        Source(
            id="canedo",
            name="Canedo re-annotation of floor dirt sets",
            status=UNAVAILABLE,
            license="none stated",
            terms="none stated",
            homepage="",
            viewpoint="Floor-robot views and synthetic composites.",
            reason="The re-annotation returns 403 anonymously and has no license.",
        ),
        Source(
            id="roboflow",
            name="Roboflow Universe floor-dirt projects",
            status=UNAVAILABLE,
            license="varies per project",
            terms="Account or API key required.",
            homepage="https://universe.roboflow.com/",
            reason="Download needs sign-in or an API key. Excluded: no sign-in.",
        ),
        Source(
            id="kaggle",
            name="Kaggle floor-dirt datasets",
            status=UNAVAILABLE,
            license="varies per dataset",
            terms="Account or API key required.",
            homepage="https://www.kaggle.com/",
            reason="Download needs sign-in or an API key. Excluded: no sign-in.",
        ),
    )
}


def get(source_id, allow_unlicensed=()):
    """Return a fetchable source or raise. Permission-gated ids need explicit opt-in."""
    source = SOURCES.get(source_id)
    if source is None:
        raise ValueError(f"not in the registry: {source_id!r}")
    if source.status == UNAVAILABLE or not source.url:
        raise ValueError(f"{source_id} is unavailable: {source.reason}")
    if source.status == PERMISSION and source_id not in set(allow_unlicensed):
        raise ValueError(
            f"{source_id} states no license; pass --allow-unlicensed {source_id} "
            "only for local private non-commercial research"
        )
    if source.status not in (ALLOWED, PERMISSION):
        raise ValueError("unknown status")
    return source


def check_url(source, url):
    """Only HTTPS to a host listed for this registry entry, with no credentials."""
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.username
        or parts.password
        or parts.port not in (None, 443)
        or (parts.hostname or "").lower() not in source.hosts
    ):
        raise ValueError(f"not a registry URL for {source.id}: {parts.hostname}")
    return url


