import mahjong

PROMPT = """[리치마작 일인 연습 3/18순]
손패(13): 11578m233p13889s
쯔모: 5m
버림패: 5z 7s
남은 패: 106장
한 장을 골라 "버림: 9s" 형식으로만 답해. 이미 화료형이면 "쯔모"라고 답해."""


def test_parse_tiles_red_five():
    assert mahjong.parse_tiles("0m05p") == ["5m", "5p", "5p"]
    assert mahjong.parse_tiles("8z") == []      # 자패는 7까지


def test_parse_simulator_prompt():
    parsed = mahjong.parse_simulator_prompt(PROMPT)
    assert parsed["drawn"] == "5m"
    assert len(parsed["hand"]) == 13
    assert mahjong.parse_simulator_prompt("아무 말") is None


def test_grammar_only_allows_tiles_in_hand():
    parsed = mahjong.parse_simulator_prompt(PROMPT)
    grammar = mahjong.build_discard_grammar(parsed["hand"] + [parsed["drawn"]])
    assert '"5m"' in grammar and '"9s"' in grammar
    assert '"4m"' not in grammar and '"z"' not in grammar
    assert grammar.startswith('root ::= "쯔모" | "버림: " tile')
    no_tsumo = mahjong.build_discard_grammar(parsed["hand"] + [parsed["drawn"]], allow_tsumo=False)
    assert "쯔모" not in no_tsumo and no_tsumo.startswith('root ::= "버림: " tile')


def test_generic_grammar_when_unknown_format():
    assert "[1-9] [mps]" in mahjong.build_discard_grammar(None)


def test_parse_model_answer_roundtrip():
    assert mahjong.parse_model_answer("버림: 9s") == {"type": "discard", "tile": "9s"}
    assert mahjong.parse_model_answer("쯔모") == {"type": "tsumo"}
    assert mahjong.parse_model_answer("") is None
    assert mahjong.to_simulator_answer({"type": "discard", "tile": "9s"}) == "버림: 9s"


def test_is_agari():
    t = mahjong.parse_tiles
    assert mahjong.is_agari(t("123456789m11122z"))          # 일반형
    assert mahjong.is_agari(t("1112345678999m5m"))          # 구련보등 + 5m
    assert mahjong.is_agari(t("1122m3344p5566s77z"))        # 치또이츠
    assert mahjong.is_agari(t("19m19p19s12345677z"))        # 국사무쌍
    assert mahjong.is_agari(t("111222333m11z456p"))         # 커쯔로도, 슌쯔로도 나뉘는 모양
    assert not mahjong.is_agari(t("123456789m1122z"))       # 13장
    assert not mahjong.is_agari(t("123456789m11z123z"))      # 자패는 슌쯔 불가
    assert not mahjong.is_agari(t("11578m233p13889s5m"))     # 시뮬레이터에서 나온 실제 손패
    assert not mahjong.is_agari(t("1111m2222p3333s44z"))     # 같은 패 4장 둘은 치또이츠가 아님


SPACED_PROMPT = """[리치마작 일인 연습 3/18순]
손패(13): 1m 1m 5m 7m 8m 2p 3p 3p 1s 3s 8s 1z(동) 1z(동)
쯔모: 5z(백)
버림패: 7s
남은 패: 106장
버림 후보 분석(위가 좋음): 샹텐은 낮을수록, 유효패는 많을수록 좋음
- 5z(백) 버림 → 2샹텐, 유효패 40장
- 1s 버림 → 2샹텐, 유효패 36장"""


def test_parse_spaced_prompt_with_candidates():
    parsed = mahjong.parse_simulator_prompt(SPACED_PROMPT)
    assert parsed["drawn"] == "5z"
    assert len(parsed["hand"]) == 13
    assert parsed["hand"].count("1z") == 2      # 후보표 줄은 손패로 읽지 않음


# ---------- 대국 반응 ----------
import random as _random


def test_pick_reaction_known_and_unknown():
    r = mahjong.pick_reaction("tenpai", _random.Random(0))
    assert r["text"] in mahjong.REACTIONS["tenpai"]["lines"]
    assert r["action"] == ["wink"] and r["priority"] == 2
    assert mahjong.pick_reaction("없는이벤트") is None


def test_reaction_actions_are_widget_actions():
    widget_actions = {"look_left", "look_right", "nod", "shake", "tilt", "blink", "wink", "wink_left", "wink_right", "smile"}
    for spec in mahjong.REACTIONS.values():
        assert set(spec["action"]) <= widget_actions


def test_queue_keeps_most_important_latest():
    q = mahjong.ReactionQueue(max_age=8)
    q.push({"event": "tenpai", "priority": 2}, now=100)
    q.push({"event": "tenpai_lost", "priority": 1}, now=101)
    q.push({"event": "win", "priority": 3}, now=102)
    assert q.pop(now=103)["event"] == "win"
    assert q.pop(now=103) is None          # 한 번 말하면 나머지는 버림


def test_queue_drops_stale_reactions():
    q = mahjong.ReactionQueue(max_age=8)
    q.push({"event": "tenpai", "priority": 2}, now=100)
    assert q.pop(now=120) is None          # 20초 지난 반응은 말하지 않음


def test_reaction_lines_are_short_enough_for_bubble():
    assert all(len(line) <= 45 for line in mahjong.all_reaction_lines())


# ---------- 판 중간 수다 / 버림 선언 ----------
def test_tile_spoken_names():
    assert [mahjong.tile_spoken(t) for t in ["1m", "7s", "9p", "1z", "5z", "7z"]] == ["일만", "칠삭", "구통", "동", "백", "중"]


def test_discard_reaction_needs_valid_tile():
    r = mahjong.pick_reaction("discard", _random.Random(1), tile="1z")
    assert r["text"].startswith("동") and r["priority"] == mahjong.DISCARD_PRIORITY
    assert mahjong.pick_reaction("discard", tile="8z") is None
    assert mahjong.pick_reaction("discard", tile="<script>") is None
    assert mahjong.pick_reaction("discard") is None


def test_all_lines_include_every_discard_announcement():
    lines = set(mahjong.all_reaction_lines())
    for t in mahjong.ALL_TILES:
        for tpl in mahjong.DISCARD_TEMPLATES:
            assert tpl.format(t=mahjong.tile_spoken(t)) in lines
    assert len(mahjong.ALL_TILES) == 34


def test_chatter_has_lower_priority_than_key_events():
    q = mahjong.ReactionQueue()
    q.push(mahjong.pick_reaction("discard", tile="1z"), now=1)
    q.push(mahjong.pick_reaction("tenpai"), now=1.1)
    assert q.pop(now=2)["event"] == "tenpai"


# ---------- 샹텐 · 실력 단계 ----------
def test_shanten_matches_known_hands():
    sh = lambda s: mahjong.shanten(tuple(mahjong.to_counts(mahjong.parse_tiles(s))))
    assert sh("123456789m11122z") == -1
    assert sh("1122m3344p5566s77z") == -1
    assert sh("19m19p19s1234567z") == 0
    assert sh("147m258p369s1234z") == 6
    assert sh("123m45699p78s115z") == 1


def test_analyze_best_discard():
    t = mahjong.parse_tiles("45m9p123m456p789s11z")
    best = mahjong.analyze_discards(t, t)[0]
    assert (best["discard"], best["shanten"], best["ukeire"]) == ("9p", 0, 7)


def test_skill_levels_never_step_back():
    t = mahjong.parse_tiles("45m9p123m456p789s11z")
    analysis = mahjong.analyze_discards(t, t)
    assert mahjong.allowed_discards(analysis, "strong") == ["9p"]
    for skill in ("strong", "normal"):
        allowed = mahjong.allowed_discards(analysis, skill)
        info = {r["discard"]: r for r in analysis}
        assert all(info[d]["shanten"] == analysis[0]["shanten"] for d in allowed)   # 샹텐 후퇴 없음
        assert 1 <= len(allowed) <= (99 if skill == "strong" else 3)


def test_unknown_skill_falls_back_to_normal():
    t = mahjong.parse_tiles("123m456p78s1135z9p5z")
    a = mahjong.analyze_discards(t, t)
    assert mahjong.allowed_discards(a, "없는단계") == mahjong.allowed_discards(a, "normal")


def test_parse_discards_line():
    assert mahjong.parse_discards_line("버림패: 1z(동) 9s 5p\n남은 패: 100장") == ["1z", "9s", "5p"]
    assert mahjong.parse_discards_line("버림패: 없음") == []
