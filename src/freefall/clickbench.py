"""Click benchmark: can this planner hit small targets on a Mac screen, and how fast?

Renders a Retina-like Mac desktop (2560x1600 pixels, 1280x800 points) with
small UI text, downscales it to each screenshot size the way the capturer
does, and asks the real Brain (planner prompt, parser, safety gate, dry-run
executor; nothing is clicked) to click each of 11 targets. A click counts
when it lands inside the target. Used by `freefall colab bench`,
`freefall strata bench` and scripts/dev/size_study.py.
"""

from __future__ import annotations

import asyncio
import io
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .capture.gate import downscale
from .types import DisplayGeometry, Frame

S = 2  # Retina scale
FONT_DIRS = (
    Path("/usr/share/fonts/truetype/dejavu"),  # Linux
    Path("/System/Library/Fonts/Supplemental"),  # macOS
    Path("C:/Windows/Fonts"),
)
FONT_FILES = {
    False: ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf"),
    True: ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf"),
}


def font(size: int, bold: bool = False):
    for folder in FONT_DIRS:
        for name in FONT_FILES[bold]:
            if (folder / name).is_file():
                return ImageFont.truetype(str(folder / name), size * S)
    return ImageFont.load_default(size * S)


def desktop(
    widgets: list[dict] | None = None,
) -> tuple[Image.Image, dict[str, tuple[str, tuple[int, int, int, int]]]]:
    """Returns the image and {key: (task, box in points)}.

    `widgets`, when given, gets every clickable thing on the screen as a
    macOS accessibility client would list it: role, title and box in points.
    """
    ws: list[dict] = widgets if widgets is not None else []

    def widget(role: str, title: str, box: tuple[int, int, int, int], **extra: str) -> None:
        ws.append({"role": role, "title": title, "box": box, **extra})

    img = Image.new("RGB", (1280 * S, 800 * S), (58, 90, 140))
    d = ImageDraw.Draw(img)

    def r(box, **kw):
        d.rectangle(tuple(v * S for v in box), **kw)

    def rr(box, radius, **kw):
        d.rounded_rectangle(tuple(v * S for v in box), radius * S, **kw)

    def t(xy, text, size=13, bold=False, fill=(20, 20, 20)):
        d.text((xy[0] * S, xy[1] * S), text, font=font(size, bold), fill=fill)

    targets: dict[str, tuple[str, tuple[int, int, int, int]]] = {}
    # Menu bar
    r((0, 0, 1280, 24), fill=(236, 236, 236))
    x = 14
    for i, name in enumerate(["Finder", "File", "Edit", "View", "Go", "Window", "Help"]):
        t((x, 4), name, 13, bold=i == 0)
        w = int(d.textlength(name, font=font(13, i == 0)) / S)
        widget("AXMenuBarItem", name, (x - 4, 0, x + w + 4, 24))
        if name in ("File", "Window"):
            targets[f"menu-{name}"] = (f"click the {name} menu in the menu bar", (x - 4, 0, x + w + 4, 24))
        x += w + 18
    t((1150, 4), "Tue 10:41", 13)
    # Finder window
    rr((40, 70, 620, 560), 10, fill=(250, 250, 250), outline=(180, 180, 180))
    r((40, 70, 620, 110), fill=(232, 232, 232))
    for i, c in enumerate([(237, 95, 87), (245, 190, 79), (98, 197, 84)]):
        d.ellipse(tuple(v * S for v in (54 + i * 20, 84, 66 + i * 20, 96)), fill=c)
    t((290, 82), "Downloads", 14, bold=True)
    rr((420, 80, 605, 102), 6, fill=(255, 255, 255), outline=(190, 190, 190))
    t((432, 84), "Search", 12, fill=(150, 150, 150))
    targets["search"] = ("click the search field in the Finder window", (420, 80, 605, 102))
    for i, title in enumerate(("Close", "Minimize", "Zoom")):
        widget("AXButton", title, (52 + i * 20, 82, 68 + i * 20, 98))
    widget("AXTextField", "", (420, 80, 605, 102), placeholder="Search")
    r((40, 110, 220, 560), fill=(240, 240, 243))
    t((54, 122), "Favorites", 11, bold=True, fill=(130, 130, 130))
    for i, name in enumerate(["AirDrop", "Recents", "Applications", "Desktop", "Documents", "Downloads"]):
        y = 144 + i * 26
        t((70, y), name, 13)
        widget("AXRow", name, (56, y - 4, 218, y + 20))
        if name in ("Applications", "Documents"):
            targets[f"side-{name}"] = (f"click {name} in the Finder sidebar", (56, y - 4, 218, y + 20))
    for i, name in enumerate(["invoice-2026.pdf", "holiday.jpg", "notes.txt", "report-final.docx"]):
        y = 130 + i * 24
        t((240, y), name, 13)
        widget("AXRow", name, (236, y - 4, 600, y + 20))
        if name in ("holiday.jpg", "report-final.docx"):
            targets[f"file-{name}"] = (f"click the file {name}", (236, y - 4, 600, y + 20))
    # TextEdit window with a Save sheet (separate from the Finder window)
    rr((660, 200, 1250, 600), 10, fill=(255, 255, 255), outline=(180, 180, 180))
    r((660, 200, 1250, 232), fill=(232, 232, 232))
    t((900, 208), "Plan — Edited", 13, bold=True)
    rr((715, 240, 1195, 410), 12, fill=(245, 245, 245), outline=(160, 160, 160))
    t((745, 260), "Do you want to save changes to “Plan”?", 13, bold=True)
    t((745, 285), "Your changes will be lost if you don’t save them.", 11)
    for name, box, fill, color in (
        ("Don’t Save", (745, 360, 855, 386), (255, 255, 255), (20, 20, 20)),
        ("Cancel", (995, 360, 1075, 386), (255, 255, 255), (20, 20, 20)),
        ("Save", (1085, 360, 1165, 386), (40, 120, 240), (255, 255, 255)),
    ):
        rr(box, 6, fill=fill, outline=(170, 170, 170))
        t((box[0] + 14, box[1] + 5), name, 13, fill=color)
        widget("AXButton", name, box)
        if name in ("Cancel", "Save"):
            targets[f"btn-{name}"] = (f"click the {name} button in the TextEdit save dialog", box)
    # Dock
    rr((330, 712, 950, 794), 18, fill=(225, 225, 230))
    for i, (name, color) in enumerate(
        [
            ("Finder", (60, 140, 230)),
            ("Safari", (30, 160, 240)),
            ("Notes", (250, 210, 60)),
            ("Mail", (70, 130, 250)),
            ("Music", (240, 60, 90)),
        ]
    ):
        x = 350 + i * 120
        rr((x, 718, x + 56, 774), 13, fill=color)
        t((x + 17, 730), name[0], 26, bold=True, fill=(255, 255, 255))
        t((x + 2, 776), name, 11)
        widget("AXDockItem", name, (x - 4, 714, x + 60, 792))
        if name in ("Notes", "Music"):
            targets[f"dock-{name}"] = (f"click the {name} icon in the Dock", (x - 4, 714, x + 60, 792))
    return img, targets


def element_payload(widgets: list[dict], width: int, height: int, seq: int = 1) -> dict:
    """An `ax.elements` payload for the drawn screen, in frame pixels, as the Mac client sends it."""
    k = width / 1280
    els = []
    for n, w in enumerate(widgets, 1):
        x0, y0, x1, y1 = w["box"]
        el = {"n": n, "role": w["role"], "x": round(x0 * k), "y": round(y0 * k)}
        el.update(w=max(1, round((x1 - x0) * k)), h=max(1, round((y1 - y0) * k)))
        if w["title"]:
            el["title"] = w["title"]
        if w.get("placeholder"):
            el["placeholder"] = w["placeholder"]
        els.append(el)
    return {"table": "bench", "frame_seq": seq, "frame": [width, height], "elements": els}


async def one(
    provider: Any, img: Image.Image, task: str, show=None, widgets: list[dict] | None = None
) -> tuple[tuple[float, float] | None, float]:
    from freefall.act.executor import Executor
    from freefall.act.quartz import DryRunBackend
    from freefall.brain import Brain, BrainConfig
    from freefall.capture.ring import FrameRing
    from freefall.clock import SessionClock
    from freefall.decide.local import LocalDecider
    from freefall.safety.gate import SafetyGate
    from freefall.safety.killswitch import KillSwitch

    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    clock = SessionClock()
    ring = FrameRing()
    frame = Frame(jpeg=buf.getvalue(), width=img.width, height=img.height, t=clock.now())
    frame.display = DisplayGeometry(1, 0, 0, 1280, 800, float(S))
    ring.push(frame)
    backend = DryRunBackend()
    killswitch = KillSwitch()
    decider = LocalDecider()
    store = None
    pressed: list[dict] = []
    executor = Executor(backend, clock, killswitch)
    if widgets is not None:
        from freefall.elements import ElementStore, parse_table

        store = ElementStore()
        store.put(parse_table(element_payload(widgets, img.width, img.height, frame.seq)))
        execute = executor.execute

        async def record(cmd, frame):  # the Mac client would press it by accessibility
            if cmd.verb in ("el_press", "el_focus", "el_type"):
                pressed.append(cmd.args["element"])
            return await execute(cmd, frame)

        executor.execute = record  # type: ignore[method-assign]
    brain = Brain(
        provider=provider,
        decider=decider,
        ring=ring,
        executor=executor,
        elements=store,
        gate=SafetyGate(decider),
        clock=clock,
        killswitch=killswitch,
        config=BrainConfig(max_turns=1),
        printer=show or (lambda message: None),
    )
    t0 = time.perf_counter()
    await brain.run(task)
    secs = time.perf_counter() - t0
    if pressed:  # element centre, frame pixels -> points
        el, k = pressed[0], 1280 / img.width
        return ((el["x"] + el["w"] / 2) * k, (el["y"] + el["h"] / 2) * k), secs
    downs = [e for e in backend.posted if e.kind == "mouse_down"]
    return ((downs[0].x, downs[0].y) if downs else None), secs


def run(
    make_provider: Callable[[], Any],
    edges: list[int],
    only: list[str] | None = None,
    out: Callable[[str], None] = print,
    verbose: bool = False,
    save: Path | None = None,
    elements: bool = False,
) -> list[dict]:
    """Run the benchmark; one summary dict per screenshot size.

    With `elements`, the planner also gets the screen's accessibility list
    (as on a real Mac) and may answer `click #N`.
    """
    widgets: list[dict] = []
    full, targets = desktop(widgets)
    if only:
        targets = {k: v for k, v in targets.items() if k in only}
    results = []
    for edge in edges:
        img = downscale(full, edge)
        if save:
            save.mkdir(parents=True, exist_ok=True)
            img.save(save / f"desktop-{edge}.png")
        hits, times = 0, []
        for name, (task, (x0, y0, x1, y1)) in targets.items():
            show = (lambda m: out(f"     | {m}")) if verbose else None
            point, secs = asyncio.run(one(make_provider(), img, task, show, widgets if elements else None))
            ok = point is not None and x0 <= point[0] <= x1 and y0 <= point[1] <= y1
            hits += ok
            times.append(secs)
            where = "no click" if point is None else f"{point[0]:.0f},{point[1]:.0f}"
            out(f"  {edge:>5} px  {name:<24} {'hit ' if ok else 'MISS'} {where:<10} {secs:5.1f} s")
        median = statistics.median(times) if times else 0.0
        how = " with the accessibility list" if elements else ""
        out(f"{edge} px{how}: {hits}/{len(targets)} clicks hit, median {median:.1f} s per step")
        results.append({"edge": edge, "elements": elements, "hits": hits, "targets": len(targets), "median_s": median})
    return results


def add_arguments(p: Any) -> None:
    p.add_argument("--edges", default="1024", help="screenshot sizes to try, e.g. 1024,1280 (default 1024)")
    p.add_argument("--only", help="comma-separated target names")
    p.add_argument("-v", "--verbose", action="store_true", help="print what the planner wrote")
    p.add_argument(
        "--elements",
        action="store_true",
        help="also give the planner the screen's accessibility list, as the Mac app does (click #N)",
    )


def edges_of(args: Any) -> list[int]:
    return [int(e) for e in str(args.edges).split(",") if e.strip()]


def only_of(args: Any) -> list[str] | None:
    return args.only.split(",") if getattr(args, "only", None) else None


VERDICT = (
    "Nothing was clicked: this is a dry run on a drawn test screen. "
    "Paste these lines into an issue or a chat to compare GPUs and screenshot sizes."
)
