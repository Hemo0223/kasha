import random
import sqlite3
from datetime import datetime, timedelta

import pytest

import character_state as cs
import db_manager
import spontaneous_talk as st
import visemes


# ---------- 기분 ----------
def test_first_run_is_not_treated_as_9_hours_idle(tmp_path):
    """DEFAULT CURRENT_TIMESTAMP(UTC) 때문에 한국에서 첫 실행부터 '9시간 방치'가 되던 버그"""
    mgr = cs.MoodManager(str(tmp_path / "k.db"))
    state = mgr.update_and_get_state("안녕")
    assert state["mood_score"] == 70
    assert "만에 말을 걸었" not in state["prompt_snippet"]


def test_long_idle_lowers_mood(tmp_path):
    mgr = cs.MoodManager(str(tmp_path / "k.db"))
    now = datetime.now()
    mgr.update_and_get_state("안녕", now=now)
    later = mgr.update_and_get_state("안녕", now=now + timedelta(hours=3))
    assert later["mood_score"] < 70
    assert "3시간 만에" in later["prompt_snippet"]


def test_keywords_change_mood(tmp_path):
    mgr = cs.MoodManager(str(tmp_path / "k.db"))
    now = datetime(2026, 12, 1, 15, 0)
    assert mgr.update_and_get_state("마작 최고", now=now)["mood_score"] > 70
    mgr2 = cs.MoodManager(str(tmp_path / "k2.db"))
    assert mgr2.update_and_get_state("짜증나", now=now)["mood_score"] < 70


def test_reading_state_does_not_save(tmp_path):
    mgr = cs.MoodManager(str(tmp_path / "k.db"))
    now = datetime.now()
    mgr.update_and_get_state("짜증나", now=now)
    saved = mgr.update_and_get_state("", now=now)["mood_score"]
    assert mgr.update_and_get_state("", now=now)["mood_score"] == saved


# ---------- 자발적 발화 ----------
@pytest.mark.parametrize("hour,slot", [(7, "morning"), (12, "lunch"), (15, "afternoon"),
                                       (19, "evening"), (23, "late_night"), (1, "late_night"), (3, "dawn")])
def test_time_slots(tmp_path, hour, slot):
    mgr = st.SpontaneousTalkManager(db_path=tmp_path / "k.db", static_dir=tmp_path)
    assert mgr.get_time_slot(datetime(2026, 12, 1, hour, 0)) == slot


def test_tts_cache_reuses_file(tmp_path):
    mgr = st.SpontaneousTalkManager(db_path=tmp_path / "k.db", static_dir=tmp_path)
    calls = []

    def fake_tts(text):
        calls.append(text)
        name = f"tts_{len(calls)}.mp3"
        (tmp_path / name).write_bytes(b"mp3")
        return f"/static/{name}"

    first = mgr.get_or_create_cached_tts("안녕", fake_tts)
    second = mgr.get_or_create_cached_tts("안녕", fake_tts)
    assert first == second and first.startswith("/static/spontaneous_")
    assert len(calls) == 1          # 두 번째는 합성하지 않음


# ---------- 입 모양 ----------
def test_viseme_shapes():
    assert [s for s, _ in visemes.word_shapes("마")] == ["closed", "A"]
    assert [s for s, _ in visemes.word_shapes("밥")] == ["closed", "A", "closed"]
    assert [s for s, _ in visemes.word_shapes("いい")] == ["I", "I"]
    assert visemes.word_shapes("麻") == [("auto", 1.0)]


def test_build_timeline_covers_word_duration():
    timeline = visemes.build_timeline([(0.5, 1.0, "안녕")], base=2.0)
    assert timeline[0][0] == 2.5
    assert timeline[-1][1] == pytest.approx(3.5)


# ---------- DB 보조 함수 ----------
def test_extract_memories():
    assert db_manager._extract_memories("내 이름은 하늘이야.") == [("이름", "하늘")]
    assert db_manager._extract_memories("내 이름은 뭐야?") == []
    assert db_manager._extract_memories("나는 콜라를 좋아해") == [("좋아함(콜라)", "콜라")]


def test_weather_pattern_ignores_gestures():
    assert db_manager.WEATHER_PATTERN.search("오늘 비 와?")
    assert not db_manager.WEATHER_PATTERN.search("눈웃음 지어줘")
    assert db_manager.get_weather_context("눈 깜빡여 봐") == ""     # 네트워크 호출 없이 바로 빈 값


def test_rag_ranking_prefers_term_at_start():
    docs = ["후리텐: 자신이 버린 패로는 론할 수 없는 상태.\n쯔모: 스스로 뽑은 패로 화료하는 것."]
    result = db_manager.rank_rag_sentences(docs, db_manager._extract_keywords("후리텐이 뭐야"))
    assert result.startswith("후리텐")


def test_chat_log_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(db_manager, "DB_PATH", tmp_path / "k.db")
    with sqlite3.connect(tmp_path / "k.db") as conn:
        conn.execute("CREATE TABLE chat_logs (id INTEGER PRIMARY KEY, user_id INT, role TEXT, content TEXT, emotion_tag TEXT)")
    db_manager.save_chat_log("user", "안녕")
    db_manager.save_chat_log("assistant", "안녕!")
    assert db_manager.get_recent_history(limit=4) == [
        {"role": "user", "content": "안녕"}, {"role": "assistant", "content": "안녕!"}]
