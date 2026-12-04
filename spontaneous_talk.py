import hashlib
import sqlite3
import random
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path

DB_PATH = "kasha.db"

# 시간대/상황별 기본 멘트 풀 (해시 캐싱되어 한 번 합성되면 이후 0초 응답)
SPONTANEOUS_POOLS = {
    "morning": [
        "하암... 아침이야? 콜라 한 캔 따야 정신이 들겠는데.",
        "일찍 일어났네. 오늘 첫 판부터 쯔모로 시작해 볼까?",
        "아침 햇살은 좀 눈부시네. 마작패 닦으면서 기다리고 있었어."
    ],
    "lunch": [
        "점심시간이네. 밥 먹을 때도 시원한 콜라가 빠질 수 없지.",
        "배고플 시간인데, 뭘 먹을지 고민되면 마작 한 판 두고 정할래?",
        "오후 텐션 올리려면 탄산 충전이 시급해."
    ],
    "afternoon": [
        "나른한 오후네. 졸리면 내가 리치 한 번 걸어줄까?",
        "슬슬 집중력 떨어질 시간이지? 잠깐 쉬면서 패나 섞자.",
        "오늘 패 흐름이 꽤 괜찮은 것 같은데, 기분 탓인가?"
    ],
    "evening": [
        "저녁 시간이야. 하루 마무리로 가볍게 반장전 어때?",
        "밤이 오니까 슬슬 승부욕이 살아나는데.",
        "오늘 하루 수고했어. 시원한 콜라 한 잔 마시면서 쉬어."
    ],
    "late_night": [
        "벌써 밤이 깊었네. 야식으로 치킨에 콜라 조합이면 완벽할 텐데.",
        "이 시간까지 안 자고 뭐 해? 설마 밤샘 마작 각이야?",
        "조용한 밤이라 패 부딪히는 소리가 더 잘 들릴 것 같아."
    ],
    "dawn": [
        "새벽 감성도 좋지만... 난 슬슬 졸린데. 콜라 카페인도 한계야.",
        "아직도 안 잤어? 내일 컨디션 망가지면 승부도 못 이긴다고.",
        "깊은 새벽이네. 무리하지 말고 적당히 마무리해."
    ],
    "idle_bored": [
        "저기... 나 심심해서 콜라 김 다 빠지겠어.",
        "너무 조용한데? 혹시 나 켜둔 거 잊어버린 건 아니지?",
        "심심하니까 혼자서라도 패산 쌓는 연습이나 하고 있어야겠다."
    ],
    "low_mood": [
        "흥, 요즘 나한테 너무 무심한 거 아니야? 콜라라도 사 오든가.",
        "기분이 영 안 나네. 역만이라도 한 번 터져야 풀릴 것 같아."
    ]
}

class SpontaneousTalkManager:
    def __init__(self, db_path=DB_PATH, static_dir=Path("static")):
        self.db_path = str(db_path)
        self.static_dir = Path(static_dir)
        self._init_table()

    @contextmanager
    def _get_conn(self):
        # sqlite3의 with는 저장만 하고 닫지 않으므로 직접 닫음
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_table(self):
        with self._get_conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tts_cache (
                    text_hash TEXT PRIMARY KEY,
                    text_content TEXT NOT NULL,
                    audio_path TEXT NOT NULL,
                    hit_count INTEGER DEFAULT 1,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

    def get_time_slot(self, now=None) -> str:
        kst = timezone(timedelta(hours=9))
        hour = (now or datetime.now(kst)).hour
        if 6 <= hour < 11:
            return "morning"
        elif 11 <= hour < 14:
            return "lunch"
        elif 14 <= hour < 18:
            return "afternoon"
        elif 18 <= hour < 22:
            return "evening"
        elif 22 <= hour or hour < 2:
            return "late_night"
        else:
            return "dawn"

    def pick_spontaneous_line(self, idle_seconds: float, mood_score: int, rng=random, now=None) -> tuple[str, str]:
        """
        현재 기분, 방치 시간, 시간대를 종합해 (트리거_종류, 발화_텍스트) 반환
        """
        # 1순위: 기분이 많이 낮을 때 (35점 미만)
        if mood_score < 35 and rng.random() < 0.6:
            return "low_mood", rng.choice(SPONTANEOUS_POOLS["low_mood"])

        # 2순위: 15분(900초) 이상 대화가 없었을 때
        if idle_seconds >= 900 and rng.random() < 0.5:
            return "idle_bored", rng.choice(SPONTANEOUS_POOLS["idle_bored"])

        # 3순위: 현재 현실 시간대 맞춤 멘트
        slot = self.get_time_slot(now)
        return slot, rng.choice(SPONTANEOUS_POOLS[slot])

    def get_or_create_cached_tts(self, text: str, make_tts_fn) -> str:
        """
        텍스트 해시로 tts_cache 조회 후, 있으면 기존 파일 재사용 / 없으면 생성 후 영구 보존
        """
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT audio_path FROM tts_cache WHERE text_hash = ?",
                (text_hash,)
            ).fetchone()

            if row:
                audio_url = row["audio_path"]
                file_path = self.static_dir / audio_url.replace("/static/", "")
                if file_path.exists():
                    conn.execute(
                        "UPDATE tts_cache SET hit_count = hit_count + 1 WHERE text_hash = ?",
                        (text_hash,)
                    )
                    return audio_url

        # 캐시에 없거나 파일이 삭제된 경우 새로 생성 (spontaneous_ 접두사로 저장해 cleanup 대상에서 제외)
        audio_url = make_tts_fn(text)
        if audio_url:
            old_file = self.static_dir / audio_url.replace("/static/", "")
            cached_name = f"spontaneous_{text_hash[:12]}.mp3"
            cached_file = self.static_dir / cached_name
            if old_file.exists():
                old_file.replace(cached_file)
                timeline = old_file.with_suffix(".json")       # 입 모양 시간표도 함께 보관
                if timeline.exists():
                    timeline.replace(cached_file.with_suffix(".json"))
                audio_url = f"/static/{cached_name}"

            with self._get_conn() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO tts_cache (text_hash, text_content, audio_path)
                    VALUES (?, ?, ?)
                """, (text_hash, text, audio_url))

        return audio_url