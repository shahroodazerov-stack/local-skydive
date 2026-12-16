"""The click benchmark behind `freefall colab bench` and `freefall strata bench`."""

from __future__ import annotations

from freefall import clickbench
from freefall.cli import main
from freefall.colab.profile import ColabProfile, save_profile

from test_strata_provider import server  # noqa: F401  (fixture: a fake OpenAI-style Qwen server)


def test_targets_lie_inside_the_screen_and_do_not_overlap():
    img, targets = clickbench.desktop()
    assert img.size == (2560, 1600) and len(targets) == 11
    boxes = [box for _task, box in targets.values()]
    for x0, y0, x1, y1 in boxes:
        assert 0 <= x0 < x1 <= 1280 and 0 <= y0 < y1 <= 800
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1], (a, b)


def test_strata_bench_scores_a_hit(server, monkeypatch, capsys):  # noqa: F811
    # The fake model always answers "click 500 923": on the 0-1000 grid that is the Notes icon.
    monkeypatch.setenv("FREEFALL_STRATA_BASE_URL", server)
    assert main(["strata", "bench", "--only", "dock-Notes,btn-Save", "--edges", "1024"]) == 0
    out = capsys.readouterr().out
    assert "dock-Notes               hit" in out and "btn-Save                 MISS" in out
    assert "1024 px: 1/2 clicks hit" in out and "Nothing was clicked" in out


def test_colab_bench_uses_the_saved_profile(server, tmp_path, monkeypatch, capsys):  # noqa: F811
    path = tmp_path / "colab.json"
    save_profile(ColabProfile(base_url=server, api_key="", model="qwen3.5-35b-a3b"), path)
    assert main(["colab", "bench", "--profile", str(path), "--only", "dock-Notes"]) == 0
    assert "1024 px: 1/1 clicks hit" in capsys.readouterr().out


def test_colab_bench_without_an_endpoint_says_what_to_do(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("FREEFALL_COLAB_BASE_URL", raising=False)
    assert main(["colab", "bench", "--profile", str(tmp_path / "none.json")]) == 1
    assert "No Colab profile" in capsys.readouterr().out
