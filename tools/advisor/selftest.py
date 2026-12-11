"""无 GUI 自检：python3 -m tools.advisor.selftest"""
from __future__ import annotations

import tempfile
from pathlib import Path

from tools.advisor import schema, session
from tools.advisor.review import compare, format_melds, format_river, parse_melds, parse_river
from tools.advisor.schema import FrameState, Meld, River


def test_tiles():
    assert schema.norm_tile("1M") == "1m"
    assert schema.norm_tile("m1") == "1m"
    assert schema.norm_tile("5mr") == "5mr"
    assert schema.norm_tile("e") == "E"
    ts = schema.parse_tiles("1m,1m 5mr 3p")
    assert ts == ["1m", "1m", "5mr", "3p"]
    c = schema.counts34(ts)
    assert c[schema.KIND_INDEX["1m"]] == 2 and c[schema.KIND_INDEX["5m"]] == 1
    try:
        schema.validate_tiles(["1m"] * 5)
    except ValueError:
        pass
    else:
        raise AssertionError("应检测到 5 张 1m")


def test_state_roundtrip():
    st = FrameState(hand=["5mr", "6p", "7p", "8p", "E", "E", "E", "1s", "9s", "C", "2s"],
                    dora=["3p"], wall_left=55)
    st.rivers[0] = [River("1m", False, True), River("9p", True, False)]
    st.melds[0] = [Meld("chi", ["1m", "2m", "3m"])]
    st.validate()
    d = st.to_dict()
    st2 = FrameState.from_dict(d)
    assert st2.hand == st.hand and st2.rivers[0][0].riichi
    assert st2.melds[0][0].type == "chi"


def test_river_text():
    r = parse_river("1m 2p* 3s! 5pr")
    assert [x.tile for x in r] == ["1m", "2p", "3s", "5pr"]
    assert r[1].tsumogiri and r[2].riichi
    assert format_river(r) == "1m 2p* 3s! 5pr"


def test_meld_text():
    ms = parse_melds("chi:1m2m3m; pon:5p 5p 5p; ankan:7s7s7s7s")
    assert [m.type for m in ms] == ["chi", "pon", "ankan"]
    assert format_melds(ms) == "chi:1m 2m 3m; pon:5p 5p 5p; ankan:7s 7s 7s 7s"


def test_session_io():
    with tempfile.TemporaryDirectory() as td:
        sess = session.new_session(td, "t", {"region": None})
        assert session.next_index(sess) == 1
        session.save_frame(sess, 1, b"PNG", auto={"hand": ["1m"]})
        session.save_frame(sess, 2, b"PNG")
        assert session.list_frames(sess) == [1, 2]
        p = session.load_sidecar(sess, 1)
        assert p["auto"]["hand"] == ["1m"] and p["label"] is None


def test_compare():
    a = FrameState(hand=["1m", "2m"], wall_left=60)
    b = FrameState(hand=["2m", "1m"], wall_left=60)
    assert compare(a, b) > 99.0
    b.wall_left = 59
    assert compare(a, b) < 99.0


def main() -> None:
    for fn in [test_tiles, test_state_roundtrip, test_river_text, test_meld_text, test_session_io, test_compare]:
        fn()
        print(f"ok  {fn.__name__}")
    print("all passed")


if __name__ == "__main__":
    main()
