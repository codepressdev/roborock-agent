"""Bounded, opt-in history on the shared decoder's monotonic receipt clock."""

from __future__ import annotations

import asyncio
import math
import secrets
import tempfile
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from av import VideoFrame
from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageStat

from . import config

INTERVAL = 0.5
HISTORY_S = 24
SESSION_S = 120
FRESH_S = 1
AUTHORITY_S = 10
PAGE = 12
WIDTH, HEIGHT = 480, 300


@dataclass(frozen=True)
class Sample:
    id: str
    at: float
    image: Image.Image


@dataclass(frozen=True)
class Permission:
    sample: Sample
    control: int
    movement: int


def thumbnail(frame: VideoFrame) -> Image.Image:
    # The viewer can reformat the same decoder frame concurrently. Copy the
    # planes without touching its cached reformatter, PTS or time base.
    if frame.width > 4096 or frame.height > 4096 or frame.width * frame.height > 4096 * 2160:
        raise ValueError("Unsupported video size.")
    private = VideoFrame(frame.width, frame.height, frame.format.name)
    for src, dst in zip(frame.planes, private.planes, strict=True):
        if src.line_size == dst.line_size:
            dst.update(src)
        else:
            a, b = memoryview(src), memoryview(dst)
            n = min(src.line_size, dst.line_size)
            for y in range(src.height):
                i, j = y * src.line_size, y * dst.line_size
                b[j:j+n] = a[i:i+n]
    image = private.to_image().convert("RGB")
    image.thumbnail((WIDTH, HEIGHT))
    return image


def change(first: Image.Image, last: Image.Image) -> str:
    def small(im):
        return im.convert("L").resize((40, 30))

    a, b = small(first), small(last)
    if first.size != last.size or min(ImageStat.Stat(im).stddev[0] for im in (a, b)) < 5:
        return "inconclusive"
    delta = ImageStat.Stat(ImageChops.difference(a, b)).rms[0] / 255
    return "little_change" if delta < .02 else "changed" if delta > .06 else "inconclusive"


def render(samples: list[Sample], origin: float, burst: bool, output) -> str | None:
    cols = min(3, len(samples))
    height = max(s.image.height for s in samples)
    stride = height + 38
    sheet = Image.new("RGB", (cols * WIDTH, math.ceil(len(samples) / cols) * stride), "#102c2a")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:  # Pillow 10.0
        font = ImageFont.load_default()
    for index, sample in enumerate(samples):
        x, y = index % cols * WIDTH, index // cols * stride
        im = sample.image
        sheet.paste(im, (x + (WIDTH - im.width) // 2, y + (height - im.height) // 2))
        label = f"{sample.id}    {sample.at - origin:+.3f} s"
        draw.text((x + 10, y + height + 6), label, font=font, fill="white")
    hint = change(samples[0].image, samples[-1].image) if burst else None
    sheet.save(output, "JPEG", quality=88)
    output.flush()
    return hint


class History:
    def __init__(self):
        self.session = None
        self.samples: deque[Sample] = deque(maxlen=48)
        self.files: deque[Path] = deque()
        self.permission: Permission | None = None
        self.changed = asyncio.Event()
        self._expiry: asyncio.TimerHandle | None = None
        self._encoder = None
        self._renders = set()
        self._pending: set[Path] = set()
        self._prune: asyncio.TimerHandle | None = None
        self._deadline = self._last = 0
        self._next = 0.0
        self.evicted = False
        self.burst: list[Sample] | None = None
        self._extra = 0.0
        self.burst_truncated = False

    def end(self):
        self.session = None
        self.permission = None
        self.burst = None
        self.samples.clear()
        self._last = 0
        self._next = 0.0
        self.evicted = False
        self.changed.set()
        if self._expiry:
            self._expiry.cancel()
        if self._prune:
            self._prune.cancel()
            self._prune = None
        # A filesystem fault must never interrupt the shared decoder or stop.
        for path in (*self.files, *self._pending):
            with suppress(OSError):
                path.unlink(missing_ok=True)
        self.files.clear()
        self._pending.clear()

    def current(self, session) -> bool:
        now = time.monotonic()
        if self.session and now >= self._deadline:
            self.end()
        if self.permission and now - self.permission.sample.at > AUTHORITY_S:
            self.permission = None
        while self.samples and now - self.samples[0].at >= HISTORY_S:
            self.samples.popleft()
            self.evicted = True
        return bool(session and session == self.session)

    def _expire_samples(self):
        self._prune = None
        if self.current(self.session) and self.samples:
            delay = self.samples[0].at + HISTORY_S - time.monotonic()
            self._prune = asyncio.get_running_loop().call_later(delay, self._expire_samples)

    def touch(self) -> str:
        if not self.current(self.session):
            self.session = secrets.token_hex(6)
        self._deadline = time.monotonic() + SESSION_S
        if self._expiry:
            self._expiry.cancel()
        self._expiry = asyncio.get_running_loop().call_later(SESSION_S, self.end)
        return self.session

    def begin_burst(self, token: Permission, at: float):
        self.burst = [max(token.sample, self.samples[-1], key=lambda s: s.at)]
        self.burst_truncated = False
        self._extra = at

    def tap(self, frame, number: int, at: float):
        if not self.session or not self.current(self.session) or number <= self._last:
            return
        regular = at >= self._next
        if not regular and (self.burst is None or at < self._extra):
            return
        if regular:
            deadline = self._next or at
            self._next = deadline + (math.floor((at - deadline) / INTERVAL) + 1) * INTERVAL
        if self._encoder is not None:
            return  # drop backlog, never queue the decoder's frames
        self._last = number
        self._extra = at + .125
        self._encoder = asyncio.create_task(self._convert(self.session, frame, number, at, regular))

    async def _convert(self, session, frame, number, at, regular):
        try:
            image = await asyncio.to_thread(thumbnail, frame)
            if not self.current(session) or time.monotonic() - at >= HISTORY_S:
                return
            sample = Sample(f"{session}-{number}", at, image)
            if regular:
                self.evicted |= len(self.samples) == self.samples.maxlen
                self.samples.append(sample)
                if self._prune is None:
                    self._expire_samples()
            if self.burst is not None and at > self.burst[-1].at:
                if len(self.burst) == PAGE:
                    self.burst_truncated = True
                    self.burst.pop()  # retain pre and early arrivals, always replace the tail
                self.burst.append(sample)
            self.changed.set()
        except Exception:
            pass  # show the gap, never substitute the previous image
        finally:
            self._encoder = None

    async def wait(self, session, after: float, *, post=False):
        async with asyncio.timeout(2):
            while self.current(session):
                frames = self.burst if post else self.samples
                if frames and frames[-1].at > after and time.monotonic() - frames[-1].at <= FRESH_S:
                    return
                self.changed.clear()
                await self.changed.wait()

    def page(self, before=None):
        frames = list(self.samples)
        if before is not None:
            index = next((i for i, s in enumerate(frames) if s.id == before), None)
            if index is None:
                raise ValueError("History unavailable.")
            frames = frames[:index]
        return frames[-PAGE:], len(frames) > PAGE

    async def export(self, session, frames, *, more=False, command=None, historical=False):
        truncated = (more or self.evicted) if command is None else self.burst_truncated
        result = {"status": "empty", "historical": historical, "truncated": truncated}
        if not frames:
            return result
        if len(self._renders) >= 2:
            raise RuntimeError("Image work busy.")
        origin = frames[-1].at if command is None else command
        # Stage in a private file. On timeout/end, unlink it immediately even
        # while the worker is finishing. Only this coroutine can publish it.
        output = tempfile.NamedTemporaryFile(dir=config.sheet_directory(), prefix="sheet-", delete=False)
        path = Path(output.name)
        self._pending.add(path)
        worker = asyncio.create_task(asyncio.to_thread(render, frames, origin, command is not None, output))
        self._renders.add(worker)

        def done(task):
            self._renders.discard(task)
            with suppress(OSError):
                output.close()
            if not task.cancelled():
                task.exception()

        worker.add_done_callback(done)
        try:
            hint = await asyncio.wait_for(asyncio.shield(worker), 2)
            if not self.current(session) or time.monotonic() - frames[-1].at >= HISTORY_S:
                raise RuntimeError("Observation ended.")
            if len(self.files) == 8:
                self.files.popleft().unlink(missing_ok=True)
            final = path.with_name(f"sheet-{secrets.token_hex(16)}.jpg")
            path.replace(final)
            self.files.append(final)
        finally:
            self._pending.discard(path)
            path.unlink(missing_ok=True)
        age = time.monotonic() - frames[-1].at
        result.update(image=str(final), status="stale" if age > FRESH_S else "fresh",
                      newest_age_s=round(age, 3), ids=[s.id for s in frames],
                      offsets_s=[round(s.at - origin, 3) for s in frames],
                      gaps_after=[a.id for a, b in zip(frames, frames[1:]) if b.at - a.at > .75])
        if more:
            result["before"] = frames[0].id
        if hint:
            result["view_change"] = hint
        return result
