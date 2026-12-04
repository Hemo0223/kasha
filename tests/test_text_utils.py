import random

import text_utils as tu


# ---------- 언어 분리 (TTS) ----------
def test_split_mixed_languages():
    assert tu.split_text_by_language("오늘 麻雀(マージャン)에서 Riichi 했어!") == [
        ("ko", "오늘"), ("ja", "麻雀(マージャン)"), ("ko", "에서"), ("en", "Riichi"), ("ko", "했어!")
    ]


def test_hanzi_without_kana_is_chinese():
    assert tu.split_text_by_language("你好") == [("zh", "你好")]


def test_symbols_only_fall_back_to_korean():
    assert tu.split_text_by_language("...") == [("ko", "...")]


def test_detect_reply_language():
    assert tu.detect_reply_language("こんにちは") == "ja"
    assert tu.detect_reply_language("你好") == "zh"
    assert tu.detect_reply_language("hello") == "en"
    assert tu.detect_reply_language("안녕 hello") == "ko"


# ---------- 고정 대사 ----------
def test_find_best_reply_exact_and_similar():
    pairs = [(tu.normalize_text(q), a, q) for q, a in [("안녕", "안녕!"), ("마작 하자", "좋아, 한 판!")]]
    assert tu.find_best_reply("안녕", pairs) == "안녕!"
    assert tu.find_best_reply("마작 하자!", pairs) == "좋아, 한 판!"
    assert tu.find_best_reply("오늘 저녁 뭐 먹지", pairs) is None


def test_load_pairs_skips_broken_lines(tmp_path):
    f = tmp_path / "chat.jsonl"
    f.write_text('{"user": "안녕", "bot": "안녕!"}\n{"bot": "심심해"}\n깨진 줄\n["리스트"]\n', encoding="utf-8")
    pairs, bot_only = tu.load_pairs(f)
    assert [p[1] for p in pairs] == ["안녕!"]
    assert bot_only == ["심심해"]


# ---------- 출력 정리 ----------
def test_strip_stage_directions_keeps_reading_aids():
    out = tu.strip_stage_directions("*웃으며* 좋아! (윙크) 麻雀(マージャン) 하자")
    assert "웃으며" not in out and "윙크" not in out
    assert "麻雀(マージャン)" in out


def test_clean_response_adds_period_and_handles_empty():
    assert tu.clean_response("좋아") == "좋아."
    assert tu.clean_response("😀😀") == "Say that again?"


# ---------- 동작 요청 ----------
def test_requested_action_order_and_wink_side():
    assert tu.requested_action("왼쪽 눈 윙크하고 끄덕여") == ["wink_left", "nod"]
    assert tu.requested_action("오른쪽 봐줘") == ["look_right"]
    assert tu.requested_action("안녕") is None


def test_split_sequence_keeps_order():
    assert tu.split_sequence("윙크하고 시간 알려준 다음에 고개 끄덕여") == [
        ("action", ["wink"]), ("say", "시간 알려준 다음에"), ("action", ["nod"])
    ]


def test_to_command():
    assert tu.to_command("시간 알려준 다음에") == "시간 알려줘"
    assert tu.to_command("이름 알려주고") == "이름 알려줘"


def test_format_date_time():
    from datetime import datetime
    assert tu.format_date_time(datetime(2026, 12, 1, 22, 5)) == ("2026년 12월 1일 화요일", "오후 10시 5분")
    assert tu.format_date_time(datetime(2026, 12, 1, 0, 30))[1] == "오전 12시 30분"


# ---------- 규칙 기반 동작 ----------
def test_gesture_rules():
    rng = random.Random(0)
    assert tu.pick_gesture_by_rule("아니, 그건 싫어.", rng=rng) == ["shake"]
    assert tu.pick_gesture_by_rule("그래, 좋아.", rng=rng) == ["nod"]
    assert tu.pick_gesture_by_rule("이번엔 쯔모!", rng=rng) == ["smile"]


def test_gesture_nod_not_triggered_inside_words():
    # '반응'의 '응'은 끄덕임이 아님
    hits = tu.pick_gesture_by_rule("반응 속도", rng=random.Random(1))
    assert "nod" not in hits


def test_gesture_always_valid_names():
    rng = random.Random(42)
    valid = set(tu.ACTION_NAMES)
    for text in ["음... 글쎄?", "ㅋㅋ 비밀", "헉 진짜?", "그냥 말", "고마워!"]:
        for emotion in ["happy", "neutral", "bored", "annoyed"]:
            assert set(tu.pick_gesture_by_rule(text, emotion, rng)) <= valid
