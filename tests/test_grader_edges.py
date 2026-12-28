"""Pin the historical text conventions using tiny synthetic archives."""

import io
import tarfile

import pytest

from aieval import catalog
from aieval.access import Refused
from aieval.access.agents import _parse


@pytest.mark.parametrize(
    "text,expected",
    [
        ("#### 18", True),
        ("#### 1,8", True),
        ("####18", False),
        ("#### 18.", False),
        ("#### 18.0", False),
        ("#### 19\n#### 18", False),
        ("#### 18\n#### 19", True),
        ("18", False),
        ("#### -18", False),
    ],
)
def test_math_grading_pins_marker_first_match_and_text_equality(monkeypatch, text, expected):
    monkeypatch.setattr(catalog, "lines", lambda name: [{"question": "?", "answer": "#### 18"}])
    suite = catalog.math_suite()
    assert suite.grade(suite.cases[0], text)["pass"] is expected


@pytest.fixture(scope="module")
def bbh(tmp_path_factory):
    archive = tmp_path_factory.mktemp("bbh") / "bbh.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        data = b'{"examples":[{"input":"?","target":"(B)"}]}'
        entry = tarfile.TarInfo("root/bbh/sample.json")
        entry.size = len(data)
        tar.addfile(entry, io.BytesIO(data))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(catalog, "asset", lambda _: archive)
        return catalog.bbh()


@pytest.mark.parametrize(
    "text,expected",
    [
        (" (B) ", True),
        ("(b)", False),
        ("(B).", False),
        ("So the answer is (B).", True),
        ("So the answer is (X). So the answer is (B).", True),
        ("So the answer is (B)..", False),
    ],
)
def test_bbh_case_punctuation_and_final_answer_convention(bbh, text, expected):
    assert bbh.grade(bbh.cases[0], text)["pass"] is expected


def test_codex_rejects_unknown_event_even_in_an_otherwise_complete_turn():
    events = """{"type":"thread.started"}
{"type":"turn.started"}
{"type":"unknown.kind"}
{"type":"item.completed","item":{"type":"agent_message","text":"ok"}}
{"type":"turn.completed","usage":{"input_tokens":20,"output_tokens":10}}"""
    with pytest.raises(Refused, match="unexpected_event"):
        _parse("codex", events)
