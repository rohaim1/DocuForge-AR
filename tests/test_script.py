import json

import pytest

from docuforge.audio.script import ScriptError, load_script, parse_script


def test_parses_object_and_normalises(demo_scenes):
    script = parse_script({"title": "t", "scenes": demo_scenes, "audio": {"intro_padding": 1.0}})
    assert [s.id for s in script.scenes] == ["s01", "s02", "s03", "s04"]
    assert script.audio_overrides == {"intro_padding": 1.0}
    s3 = script.scenes[2]
    assert s3.sfx[0].name == "impact" and s3.sfx[0].at == "end" and s3.sfx[0].offset == 0.1
    assert script.scenes[3].sfx[0].name == "shimmer"      # bare string accepted
    assert script.scenes[1].sfx == ()                      # empty list accepted


def test_accepts_bare_list(demo_scenes):
    assert len(parse_script(demo_scenes).scenes) == 4


def test_collects_all_errors():
    bad = [
        {"id": "a b", "text": "x", "mood": "calm", "pause_after": 1, "sfx": None},
        {"id": "s2", "text": "  ", "mood": "calm", "pause_after": -1, "sfx": None},
        {"id": "s3", "text": "x", "mood": "calm", "pause_after": 1},
        {"id": "s4", "text": "x", "mood": "calm", "pause_after": 1, "sfx": [{"name": "w", "at": "middle"}]},
        {"id": "s4", "text": "x", "mood": "calm", "pause_after": True, "sfx": None},
    ]
    with pytest.raises(ScriptError) as err:
        parse_script(bad)
    msg = str(err.value)
    for expected in ("id 'a b'", "text must be", "between 0 and", "missing field(s) sfx",
                     "'at' must be", "duplicate id 's4'", "pause_after must be a number"):
        assert expected in msg


def test_numeric_sfx_anchor_and_unknown_field():
    ok = parse_script([{"id": "a", "text": "x", "mood": "m", "pause_after": 0,
                        "sfx": [{"name": "hit", "at": 1.5, "gain_db": -3}]}])
    assert ok.scenes[0].sfx[0].at == 1.5
    with pytest.raises(ScriptError, match="unknown field"):
        parse_script([{"id": "a", "text": "x", "mood": "m", "pause_after": 0,
                       "sfx": [{"name": "hit", "volume": 3}]}])


def test_load_script_file(tmp_path, demo_scenes):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"scenes": demo_scenes}, ensure_ascii=False), encoding="utf-8")
    assert load_script(path).scenes[0].text.startswith("قبل")
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ScriptError, match="not valid JSON"):
        load_script(tmp_path / "bad.json")
