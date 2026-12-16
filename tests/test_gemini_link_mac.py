"""Gemini Link's macOS paths, run on any OS with fake pyobjc modules."""

import sys
import types

import pytest

from freefall import gemini_link as gl


class App:
    def __init__(self, pid, name, bundle, terminated=False):
        self._pid, self._name, self._bundle, self._term = pid, name, bundle, terminated
        self.activated = []

    def processIdentifier(self):
        return self._pid

    def localizedName(self):
        return self._name

    def bundleIdentifier(self):
        return self._bundle

    def isTerminated(self):
        return self._term

    def activateWithOptions_(self, opts):
        self.activated.append(opts)
        return True


@pytest.fixture
def mac(monkeypatch):
    """Pretend to be macOS with fake AppKit, ApplicationServices, Quartz, objc, Foundation."""
    monkeypatch.setattr(gl.sys, "platform", "darwin")
    state = types.SimpleNamespace(
        apps=[
            App(10, "Safari", "com.apple.Safari"),
            App(20, "Gemini", "com.google.Chrome.app.abc"),  # a web app install
            App(30, "Gemini", "com.google.GeminiMacOS"),  # the native app
        ],
        front=None,
        trusted=True,
        ax_tree={},
        set_attrs=[],
        windows=[],
        vision_ok=True,
    )
    state.front = state.apps[0]

    workspace = types.SimpleNamespace(
        runningApplications=lambda: state.apps,
        frontmostApplication=lambda: state.front,
    )
    appkit = types.ModuleType("AppKit")
    appkit.NSWorkspace = types.SimpleNamespace(sharedWorkspace=lambda: workspace)
    appkit.NSRunningApplication = types.SimpleNamespace(
        runningApplicationWithProcessIdentifier_=lambda pid: next((a for a in state.apps if a._pid == pid), None)
    )

    AS = types.ModuleType("ApplicationServices")
    AS.AXIsProcessTrusted = lambda: state.trusted
    AS.AXUIElementCreateApplication = lambda pid: "app"
    AS.AXUIElementSetMessagingTimeout = lambda app, t: 0
    AS.AXUIElementSetAttributeValue = lambda el, attr, v: state.set_attrs.append(attr) or 0

    def copy(el, name, _):
        node = state.ax_tree.get(el, {})
        return (0, node[name]) if name in node else (-25212, None)

    AS.AXUIElementCopyAttributeValue = copy

    quartz = types.ModuleType("Quartz")
    quartz.kCGWindowListOptionOnScreenOnly = 1
    quartz.kCGWindowListExcludeDesktopElements = 16
    quartz.kCGNullWindowID = 0
    quartz.CGWindowListCopyWindowInfo = lambda opts, wid: state.windows

    class Box:
        def __init__(self, x, y, w, h):
            self.origin = types.SimpleNamespace(x=x, y=y)
            self.size = types.SimpleNamespace(width=w, height=h)

    class Obs:
        def __init__(self, text, box):
            self.text, self.box = text, box

        def topCandidates_(self, n):
            return [types.SimpleNamespace(string=lambda: self.text)]

        def boundingBox(self):
            return self.box

    class Request:
        @classmethod
        def alloc(cls):
            return cls()

        def init(self):
            return self

        def setRecognitionLevel_(self, v):
            pass

        def setUsesLanguageCorrection_(self, v):
            pass

        def results(self):
            return [Obs("open Safari", Box(0.5, 0.8, 0.2, 0.05)), Obs("Freefall,", Box(0.1, 0.8, 0.2, 0.05))]

    class Handler:
        @classmethod
        def alloc(cls):
            return cls()

        def initWithURL_options_(self, url, opts):
            return self

        def performRequests_error_(self, reqs, err):
            return (True, None)

    objc = types.ModuleType("objc")
    objc.NULL = None

    def load_bundle(name, ns, bundle_path):
        if state.vision_ok:
            ns.update(VNRecognizeTextRequest=Request, VNImageRequestHandler=Handler)

    objc.loadBundle = load_bundle
    foundation = types.ModuleType("Foundation")
    foundation.NSURL = types.SimpleNamespace(fileURLWithPath_=lambda p: p)
    for name, mod in (
        ("AppKit", appkit),
        ("ApplicationServices", AS),
        ("Quartz", quartz),
        ("objc", objc),
        ("Foundation", foundation),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return state


def test_find_gemini_prefers_the_native_app(mac):
    proc = gl.find_gemini_process()
    assert proc.pid == 30 and proc.bundle_id == "com.google.GeminiMacOS"
    mac.apps = mac.apps[:2]
    assert gl.find_gemini_process().pid == 20  # the web app when it is the only one
    mac.apps = mac.apps[:1]
    assert gl.find_gemini_process() is None


def test_find_gemini_is_none_off_macos(monkeypatch):
    monkeypatch.setattr(gl.sys, "platform", "linux")
    assert gl.find_gemini_process() is None


def test_ax_reader_reads_and_turns_on_chromium_accessibility(mac):
    mac.ax_tree = {
        "app": {"AXWindows": ["w"]},
        "w": {"AXRole": "AXWindow", "AXChildren": ["t"]},
        "t": {"AXRole": "AXStaticText", "AXValue": "Freefall, open Notes"},
    }
    reader = gl.MacAXReader()
    assert reader.available() is None
    assert reader.read() == ["Freefall, open Notes"]
    reader.read()
    assert mac.set_attrs.count("AXManualAccessibility") == 1  # once per process
    mac.trusted = False
    assert "Accessibility permission" in reader.available()
    mac.trusted = True
    mac.apps = mac.apps[:1]
    assert reader.available() == "the Gemini app is not running" and reader.read() == []


def test_ocr_reader_captures_the_gemini_window(mac, monkeypatch):
    mac.windows = [
        {
            "kCGWindowOwnerPID": 30,
            "kCGWindowLayer": 0,
            "kCGWindowNumber": 7,
            "kCGWindowBounds": {"Width": 50, "Height": 50},
        },
        {
            "kCGWindowOwnerPID": 30,
            "kCGWindowLayer": 0,
            "kCGWindowNumber": 8,
            "kCGWindowBounds": {"Width": 900, "Height": 700},
        },
        {
            "kCGWindowOwnerPID": 30,
            "kCGWindowLayer": 25,
            "kCGWindowNumber": 9,
            "kCGWindowBounds": {"Width": 2000, "Height": 900},
        },
        {
            "kCGWindowOwnerPID": 10,
            "kCGWindowLayer": 0,
            "kCGWindowNumber": 3,
            "kCGWindowBounds": {"Width": 3000, "Height": 900},
        },
    ]
    seen = {}

    def fake_run(argv, **kw):
        seen["argv"] = argv
        with open(argv[-1], "wb") as fh:
            fh.write(b"png")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(gl.subprocess, "run", fake_run)
    reader = gl.MacOCRReader(min_interval_s=10)
    assert reader.available() is None
    assert reader.read() == ["Freefall, open Safari"]
    assert "-l8" in seen["argv"]  # the biggest normal window of Gemini
    seen.clear()
    assert reader.read() == ["Freefall, open Safari"] and not seen  # rate-limited: cached


def test_ocr_reader_unavailable_without_vision_or_window(mac, monkeypatch):
    mac.vision_ok = False
    assert gl.MacOCRReader().available() == "Apple Vision framework could not be loaded"
    mac.vision_ok = True
    reader = gl.MacOCRReader(min_interval_s=0)
    mac.windows = []
    assert reader.read() == []

    def failing(argv, **kw):
        return types.SimpleNamespace(returncode=1)

    mac.windows = [{"kCGWindowOwnerPID": 30, "kCGWindowLayer": 0, "kCGWindowNumber": 8, "kCGWindowBounds": {}}]
    monkeypatch.setattr(gl.subprocess, "run", failing)
    assert reader.read() == []


def test_front_tracker_remembers_your_app_and_brings_it_back(mac):
    tracker = gl.FrontAppTracker()
    tracker.remember()
    assert tracker.pid == 10 and tracker.name == "Safari"
    mac.front = mac.apps[2]  # you switched to Gemini
    tracker.remember()
    assert tracker.pid == 10  # Gemini is never "your app"
    assert tracker.refocus() == "Safari" and mac.apps[0].activated == [2]
    mac.front = mac.apps[0]
    assert tracker.refocus() is None  # already in front
    mac.front = mac.apps[2]
    mac.apps[0]._term = True
    assert tracker.refocus() is None


def test_make_reader_and_auto_availability(mac):
    assert isinstance(gl.make_reader("ax"), gl.MacAXReader)
    assert isinstance(gl.make_reader("ocr"), gl.MacOCRReader)
    auto = gl.make_reader("auto")
    assert isinstance(auto, gl.AutoReader) and auto.available() is None
    mac.apps = mac.apps[:1]
    assert "accessibility:" in auto.available() and "ocr:" in auto.available()
    with pytest.raises(ValueError):
        gl.make_reader("x")


def test_check_command_reports_what_it_reads(mac, capsys, monkeypatch):
    mac.ax_tree = {
        "app": {"AXWindows": ["w"]},
        "w": {"AXRole": "AXWindow", "AXChildren": ["t1", "t2"]},
        "t1": {"AXRole": "AXStaticText", "AXValue": "Freefall, open Notes"},
        "t2": {"AXRole": "AXStaticText", "AXValue": "Sure."},
    }
    monkeypatch.setattr(gl.MacOCRReader, "available", lambda self: "Screen Recording is off")
    assert gl.cmd_check(types.SimpleNamespace(verbose=True)) == 0
    out = capsys.readouterr().out
    assert "running, pid 30" in out and "accessibility: 2 text blocks" in out
    assert "ocr: unavailable (Screen Recording is off)" in out
    assert "- open Notes" in out and "--- last lines read ---" in out
    mac.ax_tree = {}
    assert gl.cmd_check(types.SimpleNamespace(verbose=False)) == 1
    assert "No conversation text" in capsys.readouterr().out


def test_link_command_prints_tasks_in_print_only_mode(monkeypatch, capsys):
    class Reader:
        name = "fake"
        frames = [[], ["Freefall, open Maps"], ["Freefall, open Maps"], ["Freefall, open Maps"]]

        def available(self):
            return None

        def read(self):
            if not self.frames:
                raise KeyboardInterrupt
            return self.frames.pop(0)

    monkeypatch.setattr(gl, "make_reader", lambda source: Reader())

    async def fast_run(self, until=None):
        for _ in range(4):
            await self.step()
            self.tracker.settle_s = 0
        raise KeyboardInterrupt

    monkeypatch.setattr(gl.GeminiLink, "run", fast_run)
    from freefall.cli import main

    assert main(["gemini-link", "--print-only", "--wake", "freefall"]) == 0
    out = capsys.readouterr().out
    assert "TASK open Maps" in out and "Gemini Link is watching" in out


def test_prime_without_clipboard(monkeypatch, capsys):
    monkeypatch.setattr(gl, "copy_to_clipboard", lambda text: False)
    assert gl.cmd_prime(None) == 0
    assert "Paste the text above" in capsys.readouterr().out
    monkeypatch.setattr(gl.sys, "platform", "linux")
    assert gl.copy_to_clipboard("x") is False


def test_start_in_brain_is_off_outside_macos(monkeypatch, capsys):
    monkeypatch.setattr(gl.sys, "platform", "linux")
    assert gl.start_in_brain(lambda *a, **k: None, types.SimpleNamespace()) is None
    assert "macOS only" in capsys.readouterr().out


def test_doctor_line_for_gemini_link(mac, monkeypatch):
    from freefall.cli import gemini_link_line

    on = types.SimpleNamespace(gemini_link=True)
    mac.ax_tree = {}
    assert gemini_link_line(on) == "on; Gemini app running, readable"
    mac.apps = mac.apps[:1]
    assert gemini_link_line(types.SimpleNamespace()).endswith("the Gemini app is not running")
    monkeypatch.setattr(gl.sys, "platform", "linux")
    import freefall.cli as cli

    monkeypatch.setattr(cli.sys, "platform", "linux")
    assert gemini_link_line(on) == "on; macOS only"
