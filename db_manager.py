import json
import re
import sqlite3
import sys
import datetime
import urllib.parse
import urllib.request
from contextlib import contextmanager
from pathlib import Path

# exe로 빌드해도 DB는 실행 파일 옆에 남도록 앱 코드와 같은 기준 사용
if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).parent
    SQL_PATH = Path(sys._MEIPASS) / "kasha.sql"
else:
    BASE_DIR = Path(__file__).resolve().parent
    SQL_PATH = BASE_DIR / "kasha.sql"
DB_PATH = BASE_DIR / "kasha.db"


@contextmanager
def _connect(row_factory=True):
    """에러가 나도 연결을 반드시 닫음. 정상 종료 시 commit."""
    conn = sqlite3.connect(DB_PATH)
    if row_factory:
        conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def init_db():
    """kasha.sql(테이블·캐릭터 설정)을 실행. 매 실행마다 돌기 때문에
    kasha.sql 안의 문장은 CREATE TABLE IF NOT EXISTS / INSERT OR IGNORE 처럼 여러 번 실행해도 안전해야 함."""
    try:
        with _connect(row_factory=False) as conn:
            if SQL_PATH.exists():
                conn.executescript(SQL_PATH.read_text(encoding="utf-8"))
    except Exception as e:
        print(f"DB 초기화/업데이트 실패: {e}")


# 코드가 사용하는 테이블 (kasha.sql 또는 기존 kasha.db에 있어야 함)
REQUIRED_TABLES = ["characters", "user_memories", "chat_logs", "rag_sources", "cached_responses"]


def missing_tables() -> list:
    """kasha.db에 없는 테이블 목록. 시작할 때 로그로 알려 주는 용도"""
    try:
        with _connect(row_factory=False) as conn:
            have = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        return [t for t in REQUIRED_TABLES if t not in have]
    except sqlite3.Error:
        return list(REQUIRED_TABLES)


def get_db():
    """호환용 (직접 닫아야 함). 새 코드는 _connect() 사용"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def get_kasha_system_prompt(user_id=1):
    try:
        with _connect() as conn:
            char = conn.execute(
                "SELECT persona_prompt, speaking_style FROM characters WHERE name = 'Kasha'").fetchone()
            memories = conn.execute(
                "SELECT memory_key, memory_value FROM user_memories WHERE user_id = ? ORDER BY updated_at DESC LIMIT 5",
                (user_id,)).fetchall()

        if not char:
            return "당신은 카샤입니다. 무심하고 간결하게 답변하세요."

        memory_text = "\n".join(f"- {m['memory_key']}: {m['memory_value']}" for m in memories) \
            if memories else "- 아직 특별한 기억이 없음"
        return f"{char['persona_prompt']}\n\n[말투 지침]\n{char['speaking_style']}\n\n[사용자에 대한 장기 기억]\n{memory_text}"
    except Exception:
        return "당신은 카샤입니다. 무심하게 답변하세요."


def get_cached_audio(trigger_key):
    try:
        with _connect() as conn:
            row = conn.execute(
                "SELECT response_text, audio_path FROM cached_responses WHERE trigger_key = ? ORDER BY RANDOM() LIMIT 1",
                (trigger_key,)).fetchone()
        return dict(row) if row else None
    except Exception:
        return None


def save_chat_log(role: str, content: str, emotion_tag: str = "neutral", user_id: int = 1):
    # 기록 저장에 실패해도 대화는 계속되도록 (테이블이 없을 때 등)
    try:
        with _connect() as conn:
            conn.execute(
                "INSERT INTO chat_logs (user_id, role, content, emotion_tag) VALUES (?, ?, ?, ?)",
                (user_id, role, content, emotion_tag)
            )
    except sqlite3.Error as e:
        print(f"[대화 기록 저장 실패] {e}")


def get_recent_history(limit: int = 6, user_id: int = 1) -> list:
    try:
        with _connect() as conn:
            rows = conn.execute(
                "SELECT role, content FROM chat_logs WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (user_id, limit)).fetchall()
    except sqlite3.Error:
        return []
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


# ==========================================
# 키워드 기반 경량 RAG 검색
# ==========================================
STOPWORDS = {"은", "는", "이", "가", "을", "를", "에", "의", "와", "과", "도", "로", "으로", "뭐", "왜", "어떻게",
             "카샤", "오늘", "지금", "진짜", "그냥"}


def _extract_keywords(text: str) -> list:
    words = re.findall(r'[가-힣a-zA-Z0-9]{2,}', text)
    cleaned = []
    for w in words:
        w_clean = re.sub(r'(은|는|이|가|을|를|에|에서|의|도|만|이야|야)$', '', w)
        if len(w_clean) >= 2 and w_clean not in STOPWORDS:
            cleaned.append(w_clean)
    return list(dict.fromkeys(cleaned))[:5]


def _split_rag_sentences(content: str) -> list:
    sentences = []
    for sentence in re.split(r"(?<=[.다])\s*\n|(?<=\.)\s+|\n|(?=\d\)\s)", content):
        sentence = re.sub(r"^\d\)\s*", "", sentence.strip())
        if sentence:
            sentences.append(sentence)
    return sentences


def rank_rag_sentences(contents: list, keywords: list, limit: int = 150) -> str:
    """문서 목록에서 키워드와 관련 있는 문장을 골라 limit 글자 이내로 이어 붙임"""
    scored = []
    for content in contents:
        for sentence in _split_rag_sentences(content):
            head = sentence[:12]   # 용어 설명은 보통 문장 앞에 용어가 옴
            score = sum((kw in sentence) + 2 * (kw in head) for kw in keywords)
            if score:
                scored.append((score, sentence))

    scored.sort(key=lambda x: -x[0])
    result = ""
    for _, sentence in scored[:3]:
        if result and len(result) + len(sentence) > limit:
            break
        result = f"{result} {sentence}".strip()
    return result[:limit]


def retrieve_rag_context(user_text: str, user_id: int = 1) -> str:
    """질문과 관련 있는 마작 지식 문장만 짧게 반환.

    - 장기기억은 시스템 프롬프트에 이미 들어가므로 여기서 중복해 넣지 않음
    - 과거 대화는 넣지 않음 (이상한 답변이 다시 학습되듯 반복되는 것 방지)
    - 앱에서 150자로 자르므로 가장 관련 있는 문장부터 채움
    """
    keywords = _extract_keywords(user_text)
    if not keywords:
        return ""
    try:
        with _connect(row_factory=False) as conn:
            contents = [c for (c,) in conn.execute("SELECT content FROM rag_sources").fetchall()]
    except sqlite3.Error:
        return ""          # 마작 지식 테이블이 없으면 RAG 없이 대화
    return rank_rag_sentences(contents, keywords)


# ==========================================
# 장기기억 추출 (규칙 기반)
# ==========================================
# 3B 모델 요약은 '항목: 콜라' 같은 잘못된 값을 만들어서, 분명한 자기소개 문장만 저장
MEMORY_PATTERNS = [
    ("이름",     r"(?:내|제) 이름은\s*([가-힣a-zA-Z]{1,12}?)(?:이야|야|이에요|예요|입니다|이라고 해|라고 해)?$"),
    ("취미",     r"(?:내|제|나의) 취미는\s*(.{1,20}?)(?:이야|야|이에요|예요|입니다)?$"),
    ("전공",     r"(?:내|제|나의) 전공은\s*(.{1,20}?)(?:이야|야|이에요|예요|입니다)?$"),
    ("목표",     r"(?:내|제|나의) 목표는\s*(.{1,30}?)(?:이야|야|이에요|예요|입니다)?$"),
    ("생일",     r"(?:내|제) 생일은\s*(\d{1,2}월\s*\d{1,2}일)"),
    ("알레르기", r"(?:나는|난|저는|전|나)\s*(.{1,15}?)\s*알레르기(?:가)?\s*있"),
    ("좋아함",   r"^(?:나는|난|저는|전|나)\s+(.{1,15}?)(?:을|를)?\s*(?:정말 |진짜 |너무 )?좋아(?:해|해요|합니다)$"),
    ("싫어함",   r"^(?:나는|난|저는|전|나)\s+(.{1,15}?)(?:을|를)?\s*(?:정말 |진짜 |너무 )?싫어(?:해|해요|합니다)$"),
]


def _extract_memories(user_text: str) -> list:
    found = []
    for sentence in re.findall(r"[^.!?。！？\n]+[.!?。！？]?", user_text):
        sentence = sentence.strip()
        if sentence.endswith(("?", "？")):   # 질문은 저장하지 않음
            continue
        sentence = sentence.rstrip(".!。！~ ")
        for key, pattern in MEMORY_PATTERNS:
            match = re.search(pattern, sentence)
            if match:
                value = match.group(1).strip()
                if re.search(r"뭐|뭔|무엇|누구|언제|몇", value):   # 물음표 없는 질문 제외
                    break
                if key in ("좋아함", "싫어함", "알레르기"):        # 대상마다 따로 저장
                    key = f"{key}({value})"
                found.append((key, value))
                break
    return found


def extract_and_save_memory_async(llm_instance, inference_lock, user_text: str, user_id: int = 1):
    """앱 코드 호환을 위해 함수 이름과 인자는 유지 (LLM은 사용하지 않음, 실제로는 동기 실행)"""
    memories = _extract_memories(user_text)
    if not memories:
        return

    try:
        with _connect(row_factory=False) as conn:
            for key, value in memories:
                # 좋아함 <-> 싫어함이 바뀌면 이전 기억 삭제
                if key.startswith(("좋아함", "싫어함")):
                    conn.execute(
                        "DELETE FROM user_memories WHERE user_id = ? AND memory_key IN (?, ?)",
                        (user_id, f"좋아함({value})", f"싫어함({value})")
                    )
                else:
                    conn.execute("DELETE FROM user_memories WHERE user_id = ? AND memory_key = ?", (user_id, key))
                conn.execute(
                    "INSERT INTO user_memories (user_id, memory_key, memory_value) VALUES (?, ?, ?)",
                    (user_id, key, value)
                )
                print(f"[장기기억 저장 완료] {key}: {value}")
    except sqlite3.Error as e:
        print(f"[장기기억 저장 오류] {e}")


# ==========================================
# 날씨 및 날짜
# ==========================================
# '눈웃음', '눈 깜빡여', '준비' 같은 말이 날씨로 인식되지 않도록 표현 단위로 검사
WEATHER_PATTERN = re.compile(
    r"날씨|기온|온도|우산|미세먼지|춥|추워|덥|더워|맑|흐려|흐림|"
    r"(?<![가-힣])(비|눈)(이|가|은|는)?\s*(와|오|올|온|내리|내려)"
)


def get_current_time_context() -> str:
    """오프라인에서도 동작하는 현재 시간/요일 문자열"""
    now = datetime.datetime.now()
    weekdays = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]
    return f"현재 시각: {now.year}년 {now.month}월 {now.day}일 ({weekdays[now.weekday()]}) {now.hour:02d}시 {now.minute:02d}분"


def get_weather_context(user_text: str, city: str = "Seoul") -> str:
    """API 키 없이 쓰는 무료 날씨 조회 (wttr.in). 날씨 질문이 아니면 바로 빈 문자열.
    인터넷이 끊겨도 1.5초 뒤 안전하게 넘어감."""
    if not WEATHER_PATTERN.search(user_text):
        return ""

    try:
        url = f"https://wttr.in/{urllib.parse.quote(city)}?format=j1&lang=ko"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            current = json.loads(resp.read().decode("utf-8"))["current_condition"][0]
        desc = current.get("lang_ko", [{"value": current["weatherDesc"][0]["value"]}])[0]["value"]
        return (f"현재 날씨({city}): {desc}, 기온 {current['temp_C']}°C "
                f"(체감 {current['FeelsLikeC']}°C), 습도 {current['humidity']}%")
    except Exception:
        return "현재 날씨: 인터넷 연결이 불안정해 밖의 날씨를 확인할 수 없음"
