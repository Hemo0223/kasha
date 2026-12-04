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


def test_generic_grammar_when_unknown_format():
    assert "[1-9] [mps]" in mahjong.build_discard_grammar(None)


def test_parse_model_answer_roundtrip():
    assert mahjong.parse_model_answer("버림: 9s") == {"type": "discard", "tile": "9s"}
    assert mahjong.parse_model_answer("쯔모") == {"type": "tsumo"}
    assert mahjong.parse_model_answer("") is None
    assert mahjong.to_simulator_answer({"type": "discard", "tile": "9s"}) == "버림: 9s"
