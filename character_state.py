import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime

DB_PATH = "kasha.db"

BASE_MOOD = 70          # 시간이 지나면 돌아오는 평상시 기분
RETURN_RATE = 0.15      # 대화 한 번마다 평상시 기분 쪽으로 당기는 비율

POSITIVE_WORDS = ["콜라", "펩시", "마작", "리치", "쯔모", "승리", "최고", "잘했", "고마워", "좋아"]
NEGATIVE_WORDS = ["후리텐", "패배", "졌어", "짜증", "바보", "멍청", "시끄러", "그만", "피곤", "귀찮", "싫어", "안 좋아"]
RON_PATTERN = re.compile(r"(?<![가-힣])론(이야|!|\.|\s|$)")   # '물론', '결론'은 제외

class MoodManager:
    def __init__(self, db_path=DB_PATH):
        self.db_path = db_path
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
                CREATE TABLE IF NOT EXISTS character_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    mood_score INTEGER DEFAULT 70,
                    cola_craving INTEGER DEFAULT 30,
                    last_interaction TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            # 첫 행의 시각은 파이썬 로컬 시각으로 넣음.
            # (DEFAULT CURRENT_TIMESTAMP 는 UTC라서, 한국에서는 첫 실행부터 '9시간 방치'로 계산되는 버그가 있었음)
            conn.execute(
                "INSERT OR IGNORE INTO character_state (id, mood_score, cola_craving, last_interaction) VALUES (1, 70, 30, ?)",
                (datetime.now().isoformat(),)
            )

    def update_and_get_state(self, user_text="", now=None):
        now = now or datetime.now()       # 테스트에서 시각을 지정할 수 있게
        with self._get_conn() as conn:
            row = conn.execute("SELECT * FROM character_state WHERE id = 1").fetchone()
            mood = row["mood_score"]
            craving = row["cola_craving"]
            last_time = datetime.fromisoformat(row["last_interaction"])

            idle_minutes = max(0.0, (now - last_time).total_seconds() / 60.0)
            hour = now.hour

            # 1. 흐른 시간만큼 기분은 평상시로, 갈증은 증가
            step = int(idle_minutes // 2)               # 2분마다 1
            if mood > BASE_MOOD:
                mood = max(BASE_MOOD, mood - step)
            else:
                mood = min(BASE_MOOD, mood + step)
            if idle_minutes >= 60:                      # 오래 방치하면 살짝 삐짐
                mood -= min(20, int(idle_minutes // 60) * 5)
            craving += min(30, int(idle_minutes // 5))

            # 2. 아래는 사용자가 실제로 말을 건 경우에만 적용 및 저장
            #    (화면 반응·혼자 말하기는 상태를 읽기만 함)
            if user_text:
                mood += round((BASE_MOOD - mood) * RETURN_RATE)

                negative = any(w in user_text for w in NEGATIVE_WORDS)
                positive = any(w in user_text for w in POSITIVE_WORDS) or RON_PATTERN.search(user_text)
                if negative:
                    mood -= 7
                elif positive:
                    mood += 4

                if 2 <= hour <= 5:
                    mood -= 2  # 새벽 시간대 텐션 다운

                if "콜라" in user_text:
                    craving -= 25      # 콜라 언급 시 갈증 해소
                elif craving >= 90:
                    craving = 20       # 너무 목마르면 알아서 한 캔 마심
                else:
                    craving += 3

            # 범위 제한 (0 ~ 100)
            mood = max(0, min(100, mood))
            craving = max(0, min(100, craving))

            if user_text:
                conn.execute("""
                    UPDATE character_state
                    SET mood_score = ?, cola_craving = ?, last_interaction = ?
                    WHERE id = 1
                """, (mood, craving, now.isoformat()))

        return self._build_prompt_context(mood, craving, hour, idle_minutes)

    def _build_prompt_context(self, mood, craving, hour, idle_minutes):
        # 기분 구간별 페르소나 지시어 및 프론트엔드 감정 태그 매핑
        if mood >= 80:
            mood_desc = "최고조로 신난 상태. 텐션이 매우 높고 장난기가 넘치며 상대를 놀리듯 유쾌하게 말합니다."
            emotion_tag = "happy"
        elif mood >= 50:
            mood_desc = "평온하고 여유로운 상태. 평소처럼 무심한 듯 능글맞은 톤을 유지합니다."
            emotion_tag = "neutral"
        elif mood >= 30:
            mood_desc = "약간 심심하거나 투덜거리는 상태. 귀찮음이 묻어나며 자극적인 마작 승부나 콜라를 원합니다."
            emotion_tag = "bored"
        else:
            mood_desc = "기분이 꽤 상했거나 심통이 난 상태. 삐진 티를 내며 퉁명스럽게 대답합니다."
            emotion_tag = "annoyed"

        # 부가 상황 지시어 조합
        extras = []
        if craving >= 70:
            extras.append("지금 탄산이 극도로 부족해 대화 끝에 콜라를 마시고 싶다는 말을 덧붙입니다.")
        if idle_minutes >= 60:
            extras.append(f"사용자가 약 {int(idle_minutes // 60)}시간 만에 말을 걸었으므로, 너무 오래 방치했다며 가볍게 타박합니다.")
        if 2 <= hour <= 5:
            extras.append("현재 시각이 새벽이라 살짝 졸리거나 나른한 기색을 비칩니다.")

        extra_str = " ".join(extras)
        prompt_snippet = f"\n[현재 감정 및 상태 (기분: {mood}/100)]\n- {mood_desc}\n- {extra_str}".strip()

        return {
            "mood_score": mood,
            "cola_craving": craving,
            "emotion_tag": emotion_tag,
            "prompt_snippet": prompt_snippet
        }