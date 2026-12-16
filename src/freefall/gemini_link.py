"""Gemini Link: drive Freefall from the Gemini desktop app on your Mac.

Google offers no API into the Gemini Mac app, and consumer Gemini accounts can
no longer sign in to Gemini CLI. Gemini Link is the workaround: it *reads* the
Gemini app's conversation on screen and turns two kinds of lines into Freefall
tasks, which the running Freefall brain plans (for example with Qwen in your
Colab runtime) and executes through its normal safety gate:

* your own words, typed or spoken to Gemini, that start with a wake word:
  ``Freefall, open Safari and search for the weather``;
* Gemini's replies that start with the marker ``FREEFALL:``, once Gemini has
  been told (``freefall gemini-link prime``) to hand Mac tasks to Freefall.

So you keep talking to Gemini on your own Google account and Gemini quota (not
Antigravity), including in voice mode when the app shows the transcript, and
Freefall does the clicking and typing.

How the conversation is read, best first:

1. macOS Accessibility (AX): the text elements of the Gemini app's windows.
   Fast and exact. Needs the Accessibility permission for the process that
   runs Freefall (the Freefall app, or Terminal for the CLI).
2. On-device OCR (Apple Vision) of the Gemini window, when AX exposes no
   text. Needs the Screen Recording permission. Nothing leaves the Mac.

Nothing here types into Gemini or clicks in it; the app is only read. Task
lines go to the brain exactly like an MCP client's ``run_task``: the current
mode (Dry-run, Background, Drive, Guide), confirmations and Esc-twice stop
all apply.
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Iterable, Protocol, Sequence

DEFAULT_WAKE_WORDS: tuple[str, ...] = ("freefall", "free fall", "skydive", "sky dive")
# Words that, alone after the wake word, mean "stop what you are doing".
STOP_WORDS = frozenset({"stop", "cancel", "abort", "halt", "stop it", "stop now", "never mind", "nevermind"})
# Lines longer than this are prose, not a task.
MAX_TASK_CHARS = 400
MIC_SOURCE = "mic"
# Placeholders in instructions ("FREEFALL: <task>") must never run.
_PLACEHOLDER_RE = re.compile(r"^[<\[{(].*[>\]})]$|^\.\.\.$|^…$")
# Text roles that hold conversation text. Editable fields (the prompt box)
# are skipped on purpose: a half-typed "Freefall, ..." must not run.
_TEXT_ROLES = frozenset({"AXStaticText", "AXHeading", "AXLink", "AXCell", "AXGroup", "AXListItem"})
_EDITABLE_ROLES = frozenset({"AXTextArea", "AXTextField", "AXComboBox", "AXSearchField", "AXSecureTextField"})

GEMINI_APP_NAMES = ("Gemini",)
# Bundle ids seen for Gemini on macOS: the native app and Chrome/Safari web
# apps installed from gemini.google.com. Matching is by substring, lowercase.
GEMINI_BUNDLE_HINTS = ("gemini",)

PRIME_EXAMPLE = "open Safari and search for the weather in Paris"
PRIME_TEXT = (
    "From now on in our chats, you have a helper on my Mac called Freefall that can see my screen and "
    "use my apps (open apps, click, type, browse, fill in forms, organise files). Whenever I ask you to "
    "do something on my computer, do not explain how; instead answer with exactly one line that starts "
    "with the word FREEFALL in capitals followed by a colon and then the complete task as a short "
    f"instruction, for example a line like FREEFALL: {PRIME_EXAMPLE}. "
    "Put that line at the start of your reply, on its own. Say the same thing out loud in voice mode. "
    "If my own message already starts with the word Freefall, Freefall has heard me directly: then just "
    "say something short like On it, without a FREEFALL line. If I only say Freefall, wait quietly for "
    "my next sentence: that sentence is for Freefall too, so again just say On it. "
    "Do not say the task is done; Freefall reports back on my screen. If I say stop, answer FREEFALL: stop. "
    "To confirm you understood, reply only with OK."
)
# Gemini says the marker in capitals; speech-to-text and people write "Freefall,".
_GEMINI_MARKER_RE = re.compile(r"^[\s>*_`\"'“‘\-•·]*FREEFALL\s*[:：]")


# --------------------------------------------------------------------------
# Parsing


def _fold(text: str) -> str:
    """Lowercase, strip accents and collapse spaces, for wake-word matching."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", text).strip().lower()


def _wake_pattern(wake_words: Iterable[str]) -> re.Pattern[str]:
    words = sorted({_fold(w) for w in wake_words if w and w.strip()}, key=len, reverse=True)
    if not words:
        raise ValueError("at least one wake word is needed")
    alt = "|".join(re.escape(w).replace(r"\ ", r"\s*") for w in words)
    # Leading decoration Gemini or speech-to-text may add: bullets, quotes,
    # markdown emphasis, a speaker label ("You:", "Me:").
    lead = r"^[\s>*_`\"'“‘\-•·]*(?:(?:you|me|user)\s*[:：]\s*)?"
    # Either "hey/ok <wake> task" (separator optional), or "<wake><sep> task".
    return re.compile(
        lead
        + r"(?:(?:hey|hi|ok|okay|yo)[\s,]+(?:"
        + alt
        + r")[\s,:：!.\-–—]+"
        + r"|(?:"
        + alt
        + r")(?:\s*task)?\s*[,:：!.\-–—]+\s*)"
        + r"(?P<task>.+)$",
        re.IGNORECASE,
    )


# After a wake word with no comma, these start prose about Freefall, not a
# request ("Freefall is great", "Freefall was slow"). "can you ..." is a request.
_PROSE_NEXT = frozenset(
    "is was are were isn't wasn't 's has have had can could will would should does did doesn't "
    "and or but of in on at to for from with by as that which who really seems looks sounds".split()
)


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _near(heard: str, wake: str, *, strict: bool = False) -> bool:
    """A misheard wake word: one edit off, two for long words like "freefall".
    strict (two words run together, "free full"): one edit at most."""
    if not heard or not wake:
        return False
    return _edit_distance(heard, wake) <= (1 if strict or len(wake) < 8 else 2)


@dataclass(frozen=True)
class Trigger:
    """One task request found in the Gemini conversation.

    source is "gemini" for Gemini's own FREEFALL: lines, "user" for wake
    word lines (your typed or spoken words) and "mic" for wake words heard
    on this Mac's microphone.
    """

    task: str
    stop: bool = False
    source: str = "user"


class TriggerParser:
    """Turn conversation lines into tasks. Pure; no I/O."""

    def __init__(self, wake_words: Iterable[str] = DEFAULT_WAKE_WORDS):
        self.wake_words = tuple(wake_words)
        self._re = _wake_pattern(self.wake_words)

    def parse_line(self, line: str, *, allow_example: bool = False) -> Trigger | None:
        folded = _fold(line)
        if not folded or len(folded) > MAX_TASK_CHARS + 40:
            return None
        m = self._re.match(folded)
        if m is None:
            return None
        # Take the task from the original line (keeps case and accents) by
        # position: folding never changes the length of ASCII text, and for
        # anything else the folded text is a fine task description.
        task = m.group("task")
        original = re.sub(r"\s+", " ", line).strip()
        if _fold(original) == folded and len(original) == len(folded):
            task = original[m.start("task") :]
        task = task.strip().strip("*_`\"'”’“‘ ").strip()
        task = re.sub(r"[\s.。!]+$", "", task).strip()
        if not task or len(task) > MAX_TASK_CHARS or _PLACEHOLDER_RE.match(task):
            return None
        source = "gemini" if _GEMINI_MARKER_RE.match(line) else "user"
        if _fold(task).rstrip(".!") in STOP_WORDS:
            return Trigger(task="stop", stop=True, source=source)
        if not allow_example and _fold(task) == _fold(PRIME_EXAMPLE):
            return None  # Gemini repeating the priming example back
        return Trigger(task=task, source=source)

    def parse_spoken(self, text: str, *, loose: bool = False) -> Trigger | None:
        """A transcript from the microphone: one spoken sentence.

        Speech-to-text often drops the comma ("Freefall open Notes") or
        misspells the wake word ("Freeful", "Free full"), and a sentence
        spoken into the mic that starts with the wake word is meant for
        Freefall. So the separator is optional here, unless the next word
        reads as prose ("Freefall is ..."), and a near miss of a wake word
        counts. The priming example is a real request when spoken.
        """
        trig = self.parse_line(text, allow_example=True)
        if trig is not None:
            return trig
        words = text.split()
        # One word first, so "Freefall is ..." is judged as prose before
        # "freefall" + "is" could pass for a two-word near miss.
        for n in (1, 2):
            if len(words) <= n:
                continue
            head = re.sub(r"[^a-z]", "", _fold(" ".join(words[:n])))
            # Two words run together ("free full") get one edit, or two when
            # the second word is the wake word's own second half ("Three fall").
            strict = n > 1 and not self._second_half(words[n - 1])
            if not any(_near(head, w, strict=strict) for w in self._squashed):
                continue
            rest = words[n:]
            nxt = [re.sub(r"[^a-z']", "", _fold(w)) for w in rest[:2]] + [""]
            if nxt[0] in _PROSE_NEXT and nxt[1] != "you":
                return None
            return self.parse_line(f"{self.wake_words[0]}, {' '.join(rest)}", allow_example=True)
        if loose:
            n = self._garbled_head(words)
            if n and len(words) > n:
                nxt = re.sub(r"[^a-z']", "", _fold(words[n]))
                if nxt not in _PROSE_NEXT:
                    return self.parse_line(f"{self.wake_words[0]}, {' '.join(words[n:])}", allow_example=True)
        return None

    def _garbled_head(self, words: Sequence[str]) -> int:
        """How many leading words are the wake word as speech-to-text writes it
        when another voice overlaps it ("Rayfall", "Free haul", "Pre call"); 0
        if none. Only used on audio cut at the moment a new voice starts."""
        heads = [re.sub(r"[^a-z]", "", _fold(w)) for w in words[:2]]
        for wake in self._squashed:
            if not wake.endswith("fall"):
                continue
            first = wake[: -len("fall")]
            if heads and heads[0].endswith("fall") and _edit_distance(heads[0], wake) <= 3:
                return 1
            if (
                len(heads) == 2
                and _edit_distance(heads[0], first) <= 2
                and re.fullmatch(r"[a-z]?(?:all|aul|awl|ol|oll)", heads[1])
            ):
                return 2
        return 0

    def _second_half(self, word: str) -> bool:
        """'fall' in "Three fall": the last part of a two-word wake word, one edit at most."""
        heard = re.sub(r"[^a-z]", "", _fold(word))
        tails = {_fold(w).split()[-1] for w in self.wake_words if len(_fold(w).split()) > 1}
        return any(_edit_distance(heard, t) <= (1 if len(t) > 3 else 0) for t in tails)

    def is_wake_only(self, text: str) -> bool:
        """Only the wake word ("Freefall.", "Hey Freefall", "Free fall?"): the
        request comes in the next sentence."""
        words = re.sub(r"[^a-z\s]", " ", _fold(text)).split()
        if words and words[0] in {"hey", "hi", "ok", "okay", "yo"}:
            words = words[1:]
        if not 1 <= len(words) <= 2:
            return False
        head = "".join(words)
        strict = len(words) > 1 and not self._second_half(words[-1])
        return any(_near(head, w, strict=strict) for w in self._squashed)

    @property
    def _squashed(self) -> list[str]:
        return [re.sub(r"[^a-z]", "", _fold(w)) for w in self.wake_words]

    def parse(self, lines: Iterable[str]) -> list[Trigger]:
        out: list[Trigger] = []
        for block in lines:
            for line in str(block).splitlines():
                trig = self.parse_line(line)
                if trig is not None:
                    out.append(trig)
        return out


class TriggerTracker:
    """Fire each new trigger once, after its text has stopped changing.

    The whole visible conversation is read on every poll. A trigger fires
    when it appears more times than it ever has, and that count has held for
    ``settle_s`` (Gemini streams replies word by word, and speech-to-text
    revises its last words). Everything visible on the first read is history
    and never fires. Counts only grow, so a message that scrolls out of view
    and back does not run twice.
    """

    def __init__(self, settle_s: float = 0.8):
        self.settle_s = max(0.0, float(settle_s))
        self.seen: Counter[Trigger] = Counter()
        self.pending: dict[Trigger, tuple[int, float]] = {}
        self.primed = False

    def update(self, triggers: Sequence[Trigger], now: float) -> list[Trigger]:
        counts = Counter(triggers)
        if not self.primed:
            self.primed = True
            self.seen = Counter(counts)
            return []
        fired: list[Trigger] = []
        for trig in dict.fromkeys(triggers):  # first-appearance order
            n = counts[trig]
            if n <= self.seen[trig]:
                self.pending.pop(trig, None)
                continue
            held = self.pending.get(trig)
            if held is None or held[0] != n:
                self.pending[trig] = (n, now)
                if self.settle_s > 0:
                    continue
                held = (n, now)
            if now - held[1] >= self.settle_s:
                fired.append(trig)
                self.seen[trig] = n
                self.pending.pop(trig, None)
        # A partial line that grew into a longer one is gone: forget it.
        for trig in list(self.pending):
            if counts[trig] < self.pending[trig][0]:
                del self.pending[trig]
        return fired


_WORD_RE = re.compile(r"[a-z0-9]+")
_FILLER = frozenset({"the", "a", "an", "please", "for", "me", "my", "to", "and", "can", "you", "could", "in", "on"})


def task_similarity(a: str, b: str) -> float:
    """Word overlap (Jaccard) of two task texts, ignoring filler words."""
    wa = {w for w in _WORD_RE.findall(_fold(a)) if w not in _FILLER}
    wb = {w for w in _WORD_RE.findall(_fold(b)) if w not in _FILLER}
    if not wa or not wb:
        return 1.0 if _fold(a) == _fold(b) else 0.0
    return len(wa & wb) / len(wa | wb)


class EchoFilter:
    """Drop Gemini's echo of a task you already gave Freefall, and vice versa.

    Say "Freefall, open Safari" and a primed Gemini may also answer
    "FREEFALL: open Safari". A trigger from the other source with a similar
    task within `window_s` is the same request, not a second one. Repeats
    from the same source ("Freefall, scroll down" twice) always run.
    """

    def __init__(self, window_s: float = 30.0, threshold: float = 0.5, mic_repeat_s: float = 6.0):
        self.window_s = window_s
        self.threshold = threshold
        # The microphone also hears Gemini reading a task back through the
        # speakers; the same task heard twice that quickly is one request.
        self.mic_repeat_s = mic_repeat_s
        self.recent: list[tuple[float, Trigger]] = []

    def is_echo(self, trig: Trigger, now: float) -> bool:
        self.recent = [(t, r) for t, r in self.recent if now - t <= self.window_s]
        for t, prev in self.recent:
            if prev.stop != trig.stop:
                continue
            other = prev.source != trig.source
            mic_again = trig.source == prev.source == MIC_SOURCE and now - t <= self.mic_repeat_s
            if other or mic_again:
                if trig.stop or task_similarity(prev.task, trig.task) >= self.threshold:
                    return True
        self.recent.append((now, trig))
        return False


# --------------------------------------------------------------------------
# Reading the Gemini app


class ConversationReader(Protocol):
    name: str

    def available(self) -> str | None:
        """None when this reader can work now, else a short reason."""

    def read(self) -> list[str]:
        """Visible conversation text, top to bottom."""


@dataclass
class GeminiProcess:
    pid: int
    name: str
    bundle_id: str


def find_gemini_process(
    names: Sequence[str] = GEMINI_APP_NAMES, bundle_hints: Sequence[str] = GEMINI_BUNDLE_HINTS
) -> GeminiProcess | None:
    """The running Gemini app, if any (macOS only). Prefers the native app."""
    if sys.platform != "darwin":
        return None
    try:
        from AppKit import NSWorkspace  # type: ignore[import-not-found]
    except Exception:
        return None
    best: GeminiProcess | None = None
    me = os.getpid()
    for app in NSWorkspace.sharedWorkspace().runningApplications():
        try:
            pid = int(app.processIdentifier())
            name = str(app.localizedName() or "")
            bundle = str(app.bundleIdentifier() or "")
        except Exception:
            continue
        if pid == me or pid <= 0:
            continue
        name_hit = name in names
        bundle_hit = any(h in bundle.lower() for h in bundle_hints)
        if not (name_hit or bundle_hit):
            continue
        proc = GeminiProcess(pid, name, bundle)
        # The native app (bundle id without a browser prefix) beats web apps.
        native = bundle_hit and not bundle.lower().startswith(("com.google.chrome", "com.apple.safari"))
        if native:
            return proc
        best = best or proc
    return best


class MacAXReader:
    """Read the Gemini app's text through the macOS Accessibility API."""

    name = "accessibility"

    def __init__(self, max_nodes: int = 8000, max_depth: int = 80, timeout_s: float = 0.6):
        self.max_nodes = max_nodes
        self.max_depth = max_depth
        self.timeout_s = timeout_s
        self._enabled_pids: set[int] = set()

    def available(self) -> str | None:
        if sys.platform != "darwin":
            return "macOS only"
        try:
            import ApplicationServices as AS  # type: ignore[import-not-found]
        except Exception:
            return "pyobjc ApplicationServices is not installed"
        if not AS.AXIsProcessTrusted():
            return "Accessibility permission is off for this process (System Settings > Privacy & Security > Accessibility)"
        if find_gemini_process() is None:
            return "the Gemini app is not running"
        return None

    def read(self) -> list[str]:
        import ApplicationServices as AS  # type: ignore[import-not-found]

        proc = find_gemini_process()
        if proc is None:
            return []
        app = AS.AXUIElementCreateApplication(proc.pid)
        try:
            AS.AXUIElementSetMessagingTimeout(app, self.timeout_s)
        except Exception:
            pass
        if proc.pid not in self._enabled_pids:
            # Chromium and Electron build their AX tree only when asked.
            for attr in ("AXManualAccessibility", "AXEnhancedUserInterface"):
                try:
                    AS.AXUIElementSetAttributeValue(app, attr, True)
                except Exception:
                    pass
            self._enabled_pids.add(proc.pid)
        return ax_text_lines(AS, app, self.max_nodes, self.max_depth)


def _ax_get(AS: Any, elem: Any, name: str) -> Any:
    try:
        err, val = AS.AXUIElementCopyAttributeValue(elem, name, None)
    except Exception:
        return None
    return val if err == 0 else None


def ax_text_lines(AS: Any, app: Any, max_nodes: int = 8000, max_depth: int = 80) -> list[str]:
    """Depth-first, document-order text of every window of `app`."""
    windows = _ax_get(AS, app, "AXWindows") or []
    out: list[str] = []
    stack: list[tuple[Any, int]] = [(w, 0) for w in reversed(list(windows))]
    visited = 0
    while stack and visited < max_nodes:
        elem, depth = stack.pop()
        visited += 1
        role = _ax_get(AS, elem, "AXRole") or ""
        role = str(role)
        if role in _EDITABLE_ROLES:
            continue
        text = None
        if role in _TEXT_ROLES or role == "AXStaticText":
            value = _ax_get(AS, elem, "AXValue")
            if isinstance(value, str) and value.strip():
                text = value
            elif role in ("AXStaticText", "AXHeading"):
                for attr in ("AXTitle", "AXDescription"):
                    v = _ax_get(AS, elem, attr)
                    if isinstance(v, str) and v.strip():
                        text = v
                        break
        if text and (not out or out[-1] != text):
            out.append(str(text))
        if depth >= max_depth:
            continue
        children = _ax_get(AS, elem, "AXChildren") or []
        for child in reversed(list(children)):
            stack.append((child, depth + 1))
    return out


class MacOCRReader:
    """Read the Gemini window with on-device OCR (Apple Vision)."""

    name = "ocr"

    def __init__(self, min_interval_s: float = 0.9):
        self.min_interval_s = min_interval_s
        self._last_at = 0.0
        self._last: list[str] = []
        self._vision: dict[str, Any] | None = None

    def available(self) -> str | None:
        if sys.platform != "darwin":
            return "macOS only"
        if find_gemini_process() is None:
            return "the Gemini app is not running"
        if self._load_vision() is None:
            return "Apple Vision framework could not be loaded"
        return None

    def _load_vision(self) -> dict[str, Any] | None:
        if self._vision is not None:
            return self._vision or None
        try:
            import objc  # type: ignore[import-not-found]

            ns: dict[str, Any] = {}
            objc.loadBundle("Vision", ns, bundle_path="/System/Library/Frameworks/Vision.framework")
            self._vision = ns if "VNRecognizeTextRequest" in ns else {}
        except Exception:
            self._vision = {}
        return self._vision or None

    @staticmethod
    def _window_id(pid: int) -> int | None:
        try:
            import Quartz  # type: ignore[import-not-found]
        except Exception:
            return None
        opts = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
        best, best_area = None, 0.0
        for info in Quartz.CGWindowListCopyWindowInfo(opts, Quartz.kCGNullWindowID) or []:
            if int(info.get("kCGWindowOwnerPID", -1)) != pid or int(info.get("kCGWindowLayer", 1)) != 0:
                continue
            b = info.get("kCGWindowBounds") or {}
            area = float(b.get("Width", 0)) * float(b.get("Height", 0))
            if area > best_area:
                best, best_area = int(info.get("kCGWindowNumber")), area
        return best

    def read(self) -> list[str]:
        now = time.monotonic()
        if now - self._last_at < self.min_interval_s:
            return self._last
        self._last_at = now
        proc = find_gemini_process()
        vision = self._load_vision()
        if proc is None or vision is None:
            return []
        wid = self._window_id(proc.pid)
        if wid is None:
            return []
        fd, path = tempfile.mkstemp(prefix="freefall-gemini-", suffix=".png")
        os.close(fd)
        try:
            done = subprocess.run(
                ["/usr/sbin/screencapture", "-x", "-o", f"-l{wid}", "-t", "png", path],
                capture_output=True,
                timeout=5,
            )
            if done.returncode != 0 or os.path.getsize(path) == 0:
                return self._last
            self._last = ocr_lines(vision, path)
            return self._last
        except (OSError, subprocess.SubprocessError):
            return self._last
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass


def ocr_lines(vision: dict[str, Any], path: str) -> list[str]:
    """Text lines of an image, top to bottom, via VNRecognizeTextRequest."""
    import objc  # type: ignore[import-not-found]
    from Foundation import NSURL  # type: ignore[import-not-found]

    request = vision["VNRecognizeTextRequest"].alloc().init()
    request.setRecognitionLevel_(0)  # accurate
    request.setUsesLanguageCorrection_(True)
    handler = vision["VNImageRequestHandler"].alloc().initWithURL_options_(NSURL.fileURLWithPath_(path), {})
    ok = handler.performRequests_error_([request], objc.NULL)
    if isinstance(ok, tuple):
        ok = ok[0]
    if not ok:
        return []
    rows: list[tuple[float, float, str]] = []
    for obs in request.results() or []:
        cands = obs.topCandidates_(1)
        if not cands:
            continue
        text = str(cands[0].string())
        box = obs.boundingBox()
        # Vision boxes are normalised with the origin at the bottom left.
        rows.append((1.0 - float(box.origin.y + box.size.height), float(box.origin.x), text))
    return group_ocr_rows(rows)


def group_ocr_rows(rows: Iterable[tuple[float, float, str]], tolerance: float = 0.008) -> list[str]:
    """Join OCR fragments that share a baseline into lines, top to bottom."""
    lines: list[tuple[float, list[tuple[float, str]]]] = []
    for top, left, text in sorted(rows):
        if lines and abs(lines[-1][0] - top) <= tolerance:
            lines[-1][1].append((left, text))
        else:
            lines.append((top, [(left, text)]))
    return [" ".join(t for _, t in sorted(parts)) for _, parts in lines]


class FrontAppTracker:
    """Remember the app you were working in before you switched to Gemini.

    When a task arrives from Gemini, Gemini's window is usually in front; the
    planner should see your work instead. `refocus()` brings that app back to
    the front without hiding or closing Gemini (a voice session keeps going).
    """

    # Apps that are never "your work": Gemini itself and Freefall.
    SKIP_HINTS = ("gemini", "freefall")

    def __init__(self) -> None:
        self.pid: int | None = None
        self.name = ""

    def remember(self) -> None:
        if sys.platform != "darwin":
            return
        try:
            from AppKit import NSWorkspace  # type: ignore[import-not-found]

            app = NSWorkspace.sharedWorkspace().frontmostApplication()
            if app is None:
                return
            bundle = str(app.bundleIdentifier() or "").lower()
            name = str(app.localizedName() or "")
            if any(h in bundle or h in name.lower() for h in self.SKIP_HINTS):
                return
            self.pid, self.name = int(app.processIdentifier()), name
        except Exception:
            return

    def refocus(self) -> str | None:
        """Activate the remembered app; its name, or None when nothing changed."""
        if sys.platform != "darwin" or self.pid is None:
            return None
        try:
            from AppKit import NSRunningApplication, NSWorkspace  # type: ignore[import-not-found]

            front = NSWorkspace.sharedWorkspace().frontmostApplication()
            if front is not None and int(front.processIdentifier()) == self.pid:
                return None
            app = NSRunningApplication.runningApplicationWithProcessIdentifier_(self.pid)
            if app is None or app.isTerminated():
                return None
            app.activateWithOptions_(1 << 1)  # NSApplicationActivateIgnoringOtherApps
            return self.name or "previous app"
        except Exception:
            return None


class AutoReader:
    """Accessibility first; OCR when AX exposes no conversation text."""

    name = "auto"

    def __init__(self, ax: ConversationReader | None = None, ocr: ConversationReader | None = None):
        self.ax = ax or MacAXReader()
        self.ocr = ocr or MacOCRReader()
        self.active = self.ax.name
        self._ax_empty = 0

    def available(self) -> str | None:
        reasons = []
        for reader in (self.ax, self.ocr):
            why = reader.available()
            if why is None:
                return None
            reasons.append(f"{reader.name}: {why}")
        return "; ".join(reasons)

    def read(self) -> list[str]:
        lines: list[str] = []
        if self.ax.available() is None:
            lines = self.ax.read()
        if sum(len(x) for x in lines) >= 12:
            self._ax_empty = 0
            self.active = self.ax.name
            return lines
        self._ax_empty += 1
        if self.ocr.available() is None:
            self.active = self.ocr.name
            return self.ocr.read()
        return lines


def make_reader(source: str) -> ConversationReader:
    if source == "ax":
        return MacAXReader()
    if source == "ocr":
        return MacOCRReader()
    if source == "auto":
        return AutoReader()
    raise ValueError(f"unknown source {source!r} (ax, ocr or auto)")


# --------------------------------------------------------------------------
# The link loop


Submit = Callable[[str], Awaitable[Any]]
Stop = Callable[[], Awaitable[Any]]


@dataclass
class LinkStats:
    reads: int = 0
    fired: int = 0
    started: int = 0
    failed: int = 0
    last_read_s: float = 0.0
    log: list[str] = field(default_factory=list)


class GeminiLink:
    """Poll the conversation, fire new triggers, queue them while busy."""

    def __init__(
        self,
        reader: ConversationReader,
        submit: Submit,
        stop: Stop,
        *,
        parser: TriggerParser | None = None,
        settle_s: float = 0.8,
        poll_s: float = 0.35,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        say: Callable[[str], None] = lambda message: print(message, flush=True),
        busy_retry_s: float = 0.6,
        max_queue: int = 8,
        front: FrontAppTracker | None = None,
        refocus_settle_s: float = 0.3,
    ):
        self.reader = reader
        self.submit = submit
        self.stop_fn = stop
        self.parser = parser or TriggerParser()
        self.tracker = TriggerTracker(settle_s)
        self.poll_s = poll_s
        self.clock = clock
        self.sleep = sleep
        self.say = say
        self.busy_retry_s = busy_retry_s
        self.max_queue = max_queue
        self.queue: list[str] = []
        self.stats = LinkStats()
        self._next_submit = 0.0
        self.front = front
        self.refocus_settle_s = refocus_settle_s
        self.echo = EchoFilter()
        self._drain_lock = asyncio.Lock()

    async def step(self) -> list[Trigger]:
        """One read + fire + submit round. Returns the triggers fired."""
        t0 = self.clock()
        if self.front is not None:
            await asyncio.to_thread(self.front.remember)
        try:
            lines = await asyncio.to_thread(self.reader.read)
        except Exception as exc:  # a flaky AX/OCR read must not end the link
            self.stats.log.append(f"read failed: {type(exc).__name__}")
            lines = None
        self.stats.reads += 1
        self.stats.last_read_s = self.clock() - t0
        fired: list[Trigger] = []
        if lines is not None:
            fired = self.tracker.update(self.parser.parse(lines), self.clock())
        for trig in fired:
            await self._accept(trig)
        await self._drain()
        return fired

    async def offer(self, trig: Trigger) -> None:
        """A trigger from outside the conversation (the microphone): same rules, same queue."""
        if self.front is not None:
            await asyncio.to_thread(self.front.remember)
        await self._accept(trig)
        await self._drain()

    async def _accept(self, trig: Trigger) -> None:
        self.stats.fired += 1
        if self.echo.is_echo(trig, self.clock()):
            self.stats.log.append(f"echo skipped: {trig.task}")
            return
        if trig.stop:
            self.queue.clear()
            self.say("Gemini Link: stop")
            try:
                await self.stop_fn()
            except Exception as exc:
                self.say(f"Gemini Link: stop failed: {exc}")
            return
        if len(self.queue) >= self.max_queue:
            self.say(f"Gemini Link: queue full, dropped: {trig.task}")
            return
        heard = " (heard)" if trig.source == MIC_SOURCE else ""
        self.say(f"Gemini Link: task{heard} -> {trig.task}")
        self.queue.append(trig.task)

    async def _drain(self) -> None:
        # The poller and the microphone both drain; one at a time, so a task
        # is never submitted twice.
        async with self._drain_lock:
            await self._drain_locked()

    async def _drain_locked(self) -> None:
        while self.queue and self.clock() >= self._next_submit:
            task = self.queue[0]
            if self.front is not None:
                switched = await asyncio.to_thread(self.front.refocus)
                if switched:
                    self.say(f"Gemini Link: back to {switched}")
                    # Let the switch land so the planner's first frame shows it.
                    await self.sleep(self.refocus_settle_s)
            try:
                result = await self.submit(task)
            except Exception as exc:
                message = str(exc)
                if "busy" in message.lower():
                    self._next_submit = self.clock() + self.busy_retry_s
                    return
                self.queue.pop(0)
                self.stats.failed += 1
                self.say(f"Gemini Link: could not start '{task}': {message}")
                continue
            self.queue.pop(0)
            self.stats.started += 1
            ident = result.get("task_id") if isinstance(result, dict) else None
            self.say(f"Gemini Link: started task #{ident}" if ident is not None else "Gemini Link: started")

    async def run(self, until: Callable[[], bool] | None = None) -> None:
        while until is None or not until():
            await self.step()
            # Back off when reads are slow (a huge conversation), never spin.
            await self.sleep(max(self.poll_s, self.stats.last_read_s * 0.5))


# --------------------------------------------------------------------------
# Hearing the wake word on this Mac's microphone (Gemini voice mode)

LISTEN_DEFAULT_STT = "parakeet:v3"
LISTEN_MAX_UTTERANCE_S = 15.0
# Digital silence (all zero samples) this long means no microphone access.
MIC_SILENT_WARN_S = 5.0
MIC_SILENT_MESSAGE = (
    'Gemini Link: the microphone gives Freefall only silence, so it cannot hear "Freefall". '
    "Allow Freefall (or your terminal) in System Settings > Privacy & Security > Microphone, "
    "check the input device in System Settings > Sound, then restart Freefall."
)
# After the wake word alone, the next sentence within this long is the task.
LISTEN_FOLLOW_UP_S = 8.0


def play_cue(kind: str) -> None:
    """A short macOS system sound: "armed" (heard the wake word, say the task)
    or "accepted" (the task went to Freefall). Silent elsewhere; never raises."""
    if sys.platform != "darwin":
        return
    name = {"armed": "Tink", "accepted": "Pop"}.get(kind)
    sound = f"/System/Library/Sounds/{name}.aiff" if name else ""
    if not sound or not os.path.exists(sound):
        return
    try:
        subprocess.Popen(["/usr/bin/afplay", sound], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


# A long utterance with no wake word is searched again from each point where
# a new, louder voice starts: you, talking over Gemini's spoken answer.
RESCAN_MIN_S = 2.5
RESCAN_MAX = 6


def speech_onsets(pcm: bytes, rate: int, *, max_n: int = RESCAN_MAX, frame_ms: int = 30) -> list[int]:
    """Byte offsets, in time order, where the sound gets clearly louder (a
    voice starting over another one), 0.1 s early so the first word is whole."""
    import array as _array
    import math

    n = max(1, rate * frame_ms // 1000)
    samples = _array.array("h", pcm[: len(pcm) // 2 * 2])
    db = []
    for i in range(0, len(samples) - n + 1, n):
        e = sum(v * v for v in samples[i : i + n]) / n
        db.append(10 * math.log10(e / 32768**2) if e > 0 else -120.0)
    ahead, before = 150 // frame_ms, 450 // frame_ms
    edge = int(0.8 * 1000 / frame_ms)
    cands = []
    for k in range(max(before, edge), len(db) - max(ahead, edge) + 1):
        jump = sum(db[k : k + ahead]) / ahead - sum(db[k - before : k]) / before
        if jump >= 4.0:
            cands.append((jump, k))
    picked: list[int] = []
    for _jump, k in sorted(cands, reverse=True):
        if all(abs(k - o) * frame_ms > 600 for o in picked):
            picked.append(k)
        if len(picked) >= max_n:
            break
    return [max(0, k * n - rate // 10) * 2 for k in sorted(picked)]


class MicTriggers:
    """Hear "Freefall, ..." said to Gemini voice mode, on this Mac's microphone.

    Gemini voice mode does not always show what you said, so the screen
    reader can miss it. This listens to the same microphone (macOS lets
    several apps record at once), cuts it into utterances with the energy
    VAD, transcribes each one with a speech model on this Mac and keeps only
    the ones that start with a wake word. Everything else you say to Gemini
    is transcribed locally and dropped; no audio or text leaves the Mac.
    """

    def __init__(
        self,
        stt: Any,
        parser: TriggerParser,
        offer: Callable[[Trigger], Awaitable[Any]],
        *,
        say: Callable[[str], None] = lambda message: print(message, flush=True),
        max_utterance_s: float = LISTEN_MAX_UTTERANCE_S,
        follow_up_s: float = LISTEN_FOLLOW_UP_S,
        cue: Callable[[str], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.stt = stt
        self.follow_up_s = follow_up_s
        self.cue = cue or (lambda kind: play_cue(kind))
        self.clock = clock
        self.armed_at: float | None = None
        self.parser = parser
        self.offer = offer
        self.say = say
        self.max_utterance_s = max_utterance_s
        self.heard = 0
        self.transcribed = 0
        self.fired = 0
        self.last_text = ""
        self.rescued = 0  # tasks found only by listening again from a voice onset
        self._failed = False

    async def run(self, chunks: Any) -> None:
        from .audio.vad import EnergyVAD

        vad = None
        silent_s, warned = 0.0, False
        async for pcm, rate in chunks:
            if vad is None:
                vad = EnergyVAD(rate=rate, max_utterance_s=self.max_utterance_s)
            # macOS hands a process without the Microphone permission exact
            # zeros, with no error. A real microphone is never that quiet.
            if not warned:
                silent_s = silent_s + len(pcm) / 2 / rate if not any(pcm) else 0.0
                if silent_s >= MIC_SILENT_WARN_S:
                    warned = True
                    self.say(MIC_SILENT_MESSAGE)
            for event in vad.feed(pcm, emit_speech=False):
                if event.kind == "end":
                    await self.utterance(event.pcm, rate)
        if vad is not None:
            for event in vad.flush():
                await self.utterance(event.pcm, rate)

    async def utterance(self, pcm: bytes, rate: int) -> Trigger | None:
        from .audio.utterance import heard_speech

        self.heard += 1
        if not heard_speech(pcm, rate):
            return None
        text = await self._transcribe(pcm, rate)
        if text is None:
            return None
        self.transcribed += 1
        self.last_text = text
        found = self._interpret(text, loose=False)
        if found is None and len(pcm) / 2 / rate >= RESCAN_MIN_S:
            # You may have talked over Gemini: the model then writes down only
            # one of the two voices. Listen again from where each voice starts.
            for start in speech_onsets(pcm, rate):
                again = await self._transcribe(pcm[start:], rate)
                if not again:
                    continue
                found = self._interpret(again, loose=True)
                if found is not None:
                    self.last_text = again
                    self.rescued += 1
                    break
        if found == "armed":
            self.armed_at = self.clock()
            self.say(f'Gemini Link: heard "{self.parser.wake_words[0].capitalize()}"; say what to do')
            self.cue("armed")
            return None
        if found is None:
            return None
        self.armed_at = None
        trig = replace(found, source=MIC_SOURCE)
        self.fired += 1
        self.cue("accepted")
        await self.offer(trig)
        return trig

    async def _transcribe(self, pcm: bytes, rate: int) -> str | None:
        from .audio.utterance import clean_transcript

        try:
            text = clean_transcript(await self.stt.transcribe(pcm, rate))
        except Exception as exc:  # one bad clip must not end the listener
            if not self._failed:
                self.say(f"Gemini Link: could not transcribe the microphone: {exc}")
                self._failed = True
            return None
        self._failed = False
        return text

    def _interpret(self, text: str, *, loose: bool) -> Trigger | str | None:
        """A task, "armed" (the wake word alone), or None."""
        now = self.clock()
        armed = self.armed_at is not None and now - self.armed_at <= self.follow_up_s
        trig = self.parser.parse_spoken(text, loose=loose)
        if trig is None and self.parser.is_wake_only(text):
            return "armed"
        if trig is None and armed:
            trig = self.parser.parse_line(f"{self.parser.wake_words[0]}, {text}", allow_example=True)
        if trig is None and self.armed_at is not None and not armed:
            self.armed_at = None
        return trig


def listen_stt(cfg: Any) -> tuple[str, str | None]:
    """(speech-to-text spec for the listener, why it cannot run or None).

    The listener hears everything said near the Mac, so it only uses speech
    recognition that runs on the Mac itself.
    """
    from .audio.local_speech import is_local, problem
    from .audio.stt import LOCAL_VENDOR
    from .config import split_spec

    stt = str(getattr(cfg, "stt", "") or "")
    stays = is_local(stt) or split_spec(stt)[0] == LOCAL_VENDOR if stt else False
    spec = str(getattr(cfg, "gemini_link_stt", "") or "") or (stt if stays else LISTEN_DEFAULT_STT)
    vendor = split_spec(spec)[0]
    if vendor in {LOCAL_VENDOR, "fake"}:
        return spec, None
    if not is_local(spec):
        return spec, (
            f"{spec} sends audio off this Mac; the Gemini Link listener hears everything you say, "
            f'so it only uses a speech model on this Mac (gemini_link_stt = "{LISTEN_DEFAULT_STT}")'
        )
    return spec, problem(spec)


async def run_listener(
    link: GeminiLink,
    cfg: Any,
    parser: TriggerParser,
    *,
    say: Callable[[str], None] = lambda message: print(message, flush=True),
    chunks: Any = None,
    stt: Any = None,
) -> MicTriggers | None:
    """Listen for the wake word until cancelled. Never raises into the caller."""
    if stt is None:
        spec, why = listen_stt(cfg)
        if why is not None:
            say(f"note: Gemini Link is not listening: {why}")
            return None
        from .audio.stt import make_stt

        try:
            stt = make_stt(spec, cfg)
        except Exception as exc:
            say(f"note: Gemini Link is not listening: {exc}")
            return None
        warm = getattr(stt, "warm", None)
        if warm is not None:
            try:
                await warm()
            except Exception as exc:
                say(f"note: Gemini Link is not listening: {exc}")
                return None
    mic = MicTriggers(stt, parser, link.offer, say=say)
    try:
        if chunks is None:
            from .audio.sources import mic_chunks

            chunks = mic_chunks(16000)
        say(f'Gemini Link: listening for "{parser.wake_words[0].capitalize()}, ..." (speech model: {stt.name})')
        await mic.run(chunks)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        say(f"note: Gemini Link stopped listening: {exc}")
    return mic


VOICE_CHECK_S = 30.0


async def voice_check(
    cfg: Any,
    *,
    seconds: float = VOICE_CHECK_S,
    out: Callable[[str], None] = lambda message: print(message, flush=True),
    chunks: Any = None,
    stt: Any = None,
    parser: TriggerParser | None = None,
) -> int:
    """Try Gemini voice mode on this Mac without running anything.

    Checks the speech model, then listens for `seconds`: prints what the Mac
    heard, whether it was a Freefall task, and, if nothing came through, the
    likely reason (no microphone permission, wrong input, wake word missed).
    Returns 0 once a task is heard.
    """
    parser = parser or TriggerParser(wake_words(getattr(cfg, "gemini_link_wake", "") or ""))
    wake = parser.wake_words[0].capitalize()
    if stt is None:
        spec, why = listen_stt(cfg)
        if why is not None:
            out(f"speech model: cannot listen: {why}")
            out("fix: freefall setup   (or Freefall app > Settings > Voice: download a speech model)")
            return 1
        from .audio.stt import make_stt

        try:
            stt = make_stt(spec, cfg)
            warm = getattr(stt, "warm", None)
            if warm is not None:
                await warm()
        except Exception as exc:
            out(f"speech model: {spec} failed to load: {exc}")
            return 1
    out(f"speech model: {stt.name} OK")
    if chunks is None:
        from .audio.sources import mic_chunks

        chunks = mic_chunks(16000)

    tasks: list[Trigger] = []
    level = {"peak": 0, "seen": 0.0}

    async def offer(trig: Trigger) -> None:
        tasks.append(trig)

    class Check(MicTriggers):
        async def utterance(self, pcm: bytes, rate: int) -> Trigger | None:
            before = self.transcribed
            trig = await super().utterance(pcm, rate)
            if self.transcribed > before:
                verdict = (
                    f"-> task: {trig.task}" if trig else ("-> wake word, waiting" if self.armed_at else "-> ignored")
                )
                out(f'heard: "{self.last_text}" {verdict}')
            return trig

    async def metered() -> Any:
        import array as _array

        async for pcm, rate in chunks:
            samples = _array.array("h", pcm[: len(pcm) - len(pcm) % 2])
            if samples:
                level["peak"] = max(level["peak"], max(abs(v) for v in samples))
            level["seen"] += len(pcm) / 2 / rate
            yield pcm, rate
            if tasks or level["seen"] >= seconds:
                return

    said: list[str] = []

    def say(message: str) -> None:
        said.append(message)
        out(message)

    mic = Check(stt, parser, offer, say=say)
    out(f'Now open Gemini voice mode (or not) and say: "{wake}, open Safari"   ({seconds:.0f} s)')
    try:
        await mic.run(metered())
    except Exception as exc:
        out(f"microphone: could not record: {exc}")
        out("fix: pip install 'freefall[voice]', and check System Settings > Sound > Input")
        return 1
    if tasks:
        out(f"OK: voice mode works. Saying this to Gemini voice mode would run: {tasks[0].task}")
        return 0
    if level["peak"] == 0:
        if MIC_SILENT_MESSAGE not in said:
            out(MIC_SILENT_MESSAGE)
    elif mic.transcribed == 0:
        out(f"microphone: works (peak level {level['peak']}), but no sentence was heard. Speak closer or louder,")
        out("or pick the right microphone in System Settings > Sound > Input.")
    else:
        out(
            f'heard speech, but no sentence started with "{wake}". Start with the wake word, e.g. "{wake}, open Safari".'
        )
    return 1


def wake_words(raw: str | None) -> list[str]:
    words = [w.strip() for w in (raw or "").split(",") if w.strip()]
    return words or list(DEFAULT_WAKE_WORDS)


async def run_in_brain(
    call: Callable[..., Awaitable[Any]],
    cfg: Any,
    *,
    reader: ConversationReader | None = None,
    say: Callable[[str], None] = lambda message: print(message, flush=True),
    retry_s: float = 5.0,
    sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """The brain's Gemini Link: wait until Gemini can be read, then watch it.

    Never raises into the brain: a missing permission or a closed Gemini app
    is reported once and retried, so opening Gemini later just works.
    """
    try:
        parser = TriggerParser(wake_words(getattr(cfg, "gemini_link_wake", "")))
        reader = reader or make_reader(getattr(cfg, "gemini_link_source", "auto") or "auto")
    except ValueError as exc:
        say(f"note: Gemini Link is off: {exc}")
        return

    async def submit(task: str) -> Any:
        return await call("run_task", text=task)

    async def stop() -> Any:
        return await call("stop")

    front = FrontAppTracker() if getattr(cfg, "gemini_link_refocus", True) else None
    link = GeminiLink(reader, submit, stop, parser=parser, say=say, sleep=sleep, clock=clock, front=front)
    listener = None
    if getattr(cfg, "gemini_link_listen", False):
        # The microphone needs no Accessibility or Screen Recording access,
        # so it starts at once, even while the screen reader waits.
        listener = asyncio.create_task(run_listener(link, cfg, parser, say=say), name="gemini-link-listen")
    try:
        last_reason = None
        while True:
            reason = await asyncio.to_thread(reader.available)
            if reason is None:
                break
            if reason != last_reason:
                say(f"note: Gemini Link is waiting: {reason}")
                last_reason = reason
            await sleep(retry_s)
        say(f"Gemini Link: watching the Gemini app (via {reader.name})")
        await link.run()
    finally:
        if listener is not None:
            listener.cancel()


def start_in_brain(
    call: Callable[..., Awaitable[Any]],
    cfg: Any,
    *,
    say: Callable[[str], None] = lambda message: print(message, flush=True),
) -> "asyncio.Task[None] | None":
    if sys.platform != "darwin":
        print("note: Gemini Link reads the Gemini desktop app and runs on macOS only", flush=True)
        return None
    return asyncio.create_task(run_in_brain(call, cfg, say=say), name="gemini-link")


# --------------------------------------------------------------------------
# CLI


def copy_to_clipboard(text: str) -> bool:
    exe = "/usr/bin/pbcopy" if sys.platform == "darwin" else None
    if exe is None or not os.path.exists(exe):
        return False
    try:
        subprocess.run([exe], input=text.encode("utf-8"), check=True, timeout=5)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def cmd_gemini_link(args: Any) -> int:
    if getattr(args, "link_cmd", None) == "prime":
        return cmd_prime(args)
    if getattr(args, "link_cmd", None) == "check":
        if getattr(args, "voice", False):
            from .config import load_config

            cfg = load_config()
            if getattr(args, "stt", ""):
                cfg.gemini_link_stt = args.stt
            try:
                return asyncio.run(voice_check(cfg, seconds=args.seconds))
            except KeyboardInterrupt:
                return 130
        return cmd_check(args)
    wake = wake_words(args.wake)
    try:
        parser = TriggerParser(wake)
        reader = make_reader(args.source)
    except ValueError as exc:
        print(f"gemini-link: {exc}", file=sys.stderr)
        return 2
    listen = bool(getattr(args, "listen", False))
    why = reader.available()
    if why is not None:
        print(f"gemini-link: cannot read the Gemini app: {why}", file=sys.stderr)
        print("Open the Gemini app (Option+Shift+Space), then run: freefall gemini-link check", file=sys.stderr)
        if not listen:
            return 1
        print("gemini-link: listening on the microphone only", file=sys.stderr)
    listen_cfg = None
    if listen:
        from .config import load_config

        listen_cfg = load_config()
        if getattr(args, "stt", ""):
            listen_cfg.gemini_link_stt = args.stt
        _spec, problem = listen_stt(listen_cfg)
        if problem is not None:
            print(f"gemini-link: cannot listen: {problem}", file=sys.stderr)
            return 1

    if args.print_only:

        async def submit(task: str) -> Any:
            print(f"TASK {task}", flush=True)
            return {}

        async def stop() -> Any:
            print("STOP", flush=True)
            return {}

        closer = None
    else:
        from .mcp import Bridge

        bridge = Bridge()

        async def submit(task: str) -> Any:
            return await bridge.call(
                "run_task", text=task, mode=args.mode, provider=args.provider, decider=args.decider
            )

        async def stop() -> Any:
            return await bridge.call("stop")

        closer = bridge.close

    front = None if args.no_refocus or args.print_only else FrontAppTracker()
    link = GeminiLink(reader, submit, stop, parser=parser, settle_s=args.settle, poll_s=args.poll, front=front)
    if why is None:
        print(
            "Gemini Link is watching the Gemini app"
            f" (reading via {reader.name}; wake words: {', '.join(wake)}; Ctrl+C to quit).\n"
            "Say or type to Gemini:  Freefall, open Safari and search for the weather\n"
            "Or prime Gemini once with: freefall gemini-link prime",
            flush=True,
        )

    async def main() -> None:
        listener = None
        if listen_cfg is not None:
            listener = asyncio.create_task(run_listener(link, listen_cfg, parser))
        try:
            if why is None:
                await link.run()
            elif listener is not None:
                await listener
        finally:
            if listener is not None:
                listener.cancel()
            if closer is not None:
                await closer()

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    return 0


def cmd_prime(args: Any) -> int:
    copied = copy_to_clipboard(PRIME_TEXT)
    print(PRIME_TEXT)
    print()
    if copied:
        print("Copied to the clipboard. Paste it into a new Gemini chat (Option+Shift+Space) and send it,")
    else:
        print("Paste the text above into a new Gemini chat and send it,")
    print(
        "or save it once under Gemini > Settings > Personal context / Saved info so every chat,\n"
        "including voice, follows it. Then run: freefall gemini-link"
    )
    return 0


def cmd_check(args: Any) -> int:
    proc = find_gemini_process()
    print(
        f"Gemini app: {'running, pid ' + str(proc.pid) + ' (' + (proc.bundle_id or proc.name) + ')' if proc else 'not running'}"
    )
    status = 0
    lines: list[str] = []
    for reader in (MacAXReader(), MacOCRReader()):
        why = reader.available()
        if why is not None:
            print(f"{reader.name}: unavailable ({why})")
            continue
        t0 = time.monotonic()
        try:
            got = reader.read()
        except Exception as exc:
            print(f"{reader.name}: read failed ({type(exc).__name__}: {exc})")
            status = 1
            continue
        took = time.monotonic() - t0
        chars = sum(len(x) for x in got)
        print(f"{reader.name}: {len(got)} text blocks, {chars} characters in {took * 1000:.0f} ms")
        lines = lines or got
    if not lines:
        print("No conversation text could be read. Grant Accessibility (and Screen Recording for OCR) to the")
        print("app that runs Freefall, open a Gemini chat window, and try again.")
        return 1
    triggers = TriggerParser().parse(lines)
    print(f"Task lines visible now: {len(triggers)} (history; only new ones run)")
    for trig in triggers[-5:]:
        print(f"  - {trig.task}")
    if getattr(args, "verbose", False):
        print("--- last lines read ---")
        for line in lines[-25:]:
            print(line[:200])
    return status


def add_parser(sub: Any) -> Any:
    p = sub.add_parser(
        "gemini-link",
        help="let the Gemini desktop app start Freefall tasks (reads Gemini's conversation; your Gemini quota)",
    )
    p.add_argument("--source", choices=("auto", "ax", "ocr"), default="auto", help="how to read Gemini (default auto)")
    p.add_argument("--wake", default="", help="comma-separated wake words (default: freefall, free fall, skydive)")
    p.add_argument("--mode", choices=("dry-run", "background", "drive", "guide"), default=None)
    p.add_argument("--provider", default=None, help="planner for these tasks, e.g. colab:qwen3.5-35b-a3b")
    p.add_argument("--decider", default=None)
    p.add_argument("--settle", type=float, default=0.8, help="seconds a line must hold still before it runs")
    p.add_argument("--poll", type=float, default=0.35, help="seconds between reads")
    p.add_argument("--print-only", action="store_true", help="print tasks instead of running them")
    p.add_argument(
        "--listen",
        action="store_true",
        help='also hear "Freefall, ..." on the microphone (Gemini voice mode); on-device speech model only',
    )
    p.add_argument("--stt", default="", help="speech model for --listen (default parakeet:v3)")
    p.add_argument(
        "--no-refocus",
        action="store_true",
        help="leave Gemini in front when a task starts (default: bring back the app you were using)",
    )
    lsub = p.add_subparsers(dest="link_cmd")
    lsub.add_parser("prime", help="copy the one-time instruction that teaches Gemini to hand tasks to Freefall")
    chk = lsub.add_parser("check", help="test reading the Gemini app (Accessibility and OCR)")
    chk.add_argument("--verbose", action="store_true", help="print the last lines read")
    chk.add_argument(
        "--voice",
        action="store_true",
        help='try voice mode: say "Freefall, open Safari" and see what the Mac hears (runs nothing)',
    )
    chk.add_argument("--seconds", type=float, default=VOICE_CHECK_S, help="how long --voice listens (default 30)")
    p.set_defaults(func=cmd_gemini_link)
    return p
