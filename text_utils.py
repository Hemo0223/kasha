"""카샤의 텍스트 처리 함수 모음 (모델 없이 동작 → 단위 테스트 가능)

kasha_app.py 에서 그대로 옮겨 온 함수들입니다. 동작은 원본과 같습니다.
- 언어별 분리(TTS용), 입력 정규화, 고정 대사 검색
- 지문 제거, 출력 정리
- 동작 요청 해석, 요청 순서 분해, 명령형 다듬기
- 규칙 기반 동작 선택 (LLM 추가 호출 대신)
"""

import json
import random
import re
from difflib import SequenceMatcher
from pathlib import Path

# ==========================================
# 1. 한·중·일·영 혼합 텍스트 언어별 분리 (TTS용)
# ==========================================
_LANG_TOKEN = re.compile(
    r"([぀-ヿー]+)"     # group(1): 일본어 가나 (히라가나, 가타카나, 장음부호)
    r"|([가-힣ㄱ-ㅎㅏ-ㅣ]+)"    # group(2): 한국어
    r"|([一-鿿]+)"     # group(3): 한자 (중국어 간체/번체 및 일본어 한자)
    r"|([a-zA-Z]+)"            # group(4): 영어
)


def split_text_by_language(text: str) -> list[tuple[str, str]]:
    """
    한·중·일·영 혼합 텍스트를 언어별 청크 [(언어코드, 텍스트), ...] 리스트로 분리합니다.
    예: "오늘 麻雀(マージャン)에서 Riichi 했어!"
        -> [("ko", "오늘"), ("ja", "麻雀(マージャン)"), ("ko", "에서"), ("en", "Riichi"), ("ko", "했어!")]
        (가나 옆의 한자는 일본어로, 괄호·숫자는 앞 언어 조각에 붙음)
    """
    raw_tokens = []
    last_idx = 0

    for match in _LANG_TOKEN.finditer(text):
        start, end = match.span()
        inter_text = text[last_idx:start]
        if inter_text:
            raw_tokens.append(("punct", inter_text))

        if match.group(1):
            raw_tokens.append(("ja", match.group(0)))
        elif match.group(2):
            raw_tokens.append(("ko", match.group(0)))
        elif match.group(3):
            raw_tokens.append(("hanzi", match.group(0)))
        else:
            raw_tokens.append(("en", match.group(0)))

        last_idx = end

    if last_idx < len(text):
        raw_tokens.append(("punct", text[last_idx:]))

    # 2차 문맥 판별: 'hanzi'(한자)가 일본어 한자(ja)인지 중국어(zh)인지 주변 토큰으로 결정
    resolved_tokens = []
    for i, (tok_type, tok_val) in enumerate(raw_tokens):
        if tok_type == "hanzi":
            prev_lang = next((t for t, _ in reversed(raw_tokens[:i]) if t != "punct"), None)
            next_lang = next((t for t, _ in raw_tokens[i + 1:] if t != "punct"), None)
            resolved_tokens.append(("ja" if "ja" in (prev_lang, next_lang) else "zh", tok_val))
        else:
            resolved_tokens.append((tok_type, tok_val))

    # 3차 병합: 같은 언어끼리 합치고, 공백/숫자/문장부호는 직전 언어에 흡수
    segments = []
    current_lang = None
    buffer = ""

    for tok_type, tok_val in resolved_tokens:
        if tok_type == "punct":
            buffer += tok_val
            continue

        if current_lang is None:
            current_lang = tok_type
            buffer += tok_val
        elif tok_type == current_lang:
            buffer += tok_val
        else:
            if buffer.strip():
                segments.append((current_lang, buffer.strip()))
            current_lang = tok_type
            buffer = tok_val

    if buffer.strip():
        segments.append((current_lang or "ko", buffer.strip()))

    # 발음할 글자가 없는 순수 기호 세그먼트 정리
    cleaned_segments = []
    for lang, seg_text in segments:
        if not re.search(r"[가-힣a-zA-Z0-9぀-ヿ一-鿿]", seg_text):
            if cleaned_segments:
                p_lang, p_text = cleaned_segments[-1]
                cleaned_segments[-1] = (p_lang, p_text + " " + seg_text)
        else:
            cleaned_segments.append((lang, seg_text))

    return cleaned_segments if cleaned_segments else [("ko", text)]


def detect_reply_language(text: str) -> str:
    """사용자 입력 언어 → "ja" / "zh" / "en" / "ko" (한국어가 섞이면 ko)"""
    if re.search(r"[぀-ヿ]", text):
        return "ja"
    if re.search(r"[一-鿿]", text) and not re.search(r"[가-힣]", text):
        return "zh"
    if re.search(r"[a-zA-Z]", text) and not re.search(r"[가-힣]", text):
        return "en"
    return "ko"


# ==========================================
# 2. 고정 대사(chat.jsonl) 검색
# ==========================================
SIMILARITY_THRESHOLD = 0.80


def normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s가-힣]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def load_pairs(file_path):
    """chat.jsonl → (질문-답 쌍 목록, 답만 있는 대사 목록)"""
    pairs, bot_only = [], []
    file_path = Path(file_path)
    if not file_path.is_file():
        return pairs, bot_only

    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(item, dict):
                continue
            u, b = item.get("user"), item.get("bot")
            if isinstance(b, str) and b.strip():
                if isinstance(u, str) and u.strip():
                    pairs.append((normalize_text(u), b.strip(), u.strip()))
                elif "user" not in item:
                    bot_only.append(b.strip())
    return pairs, bot_only


def find_best_reply(user_input: str, pairs, threshold: float = SIMILARITY_THRESHOLD, rng=random):
    if not pairs:
        return None
    normalized_query = normalize_text(user_input)
    if not normalized_query:
        return None

    exact_matches = [answer for norm_q, answer, _ in pairs if normalized_query == norm_q]
    if exact_matches:
        return rng.choice(exact_matches)

    best_score = 0.0
    candidates = []
    for norm_q, answer, _ in pairs:
        score = SequenceMatcher(None, normalized_query, norm_q).ratio()
        if score > best_score:
            best_score = score
            candidates = [answer]
        elif score == best_score:
            candidates.append(answer)

    return rng.choice(candidates) if best_score >= threshold and candidates else None


# ==========================================
# 3. LLM 출력 정리
# ==========================================
_ALLOWED_OUTPUT_CHARS = re.compile(
    r"[^가-힣ㄱ-ㅎㅏ-ㅣa-zA-Z0-9぀-ヿー一-鿿\s,.?!'\"~():;/\-。？！、]"
)
_VALID_TEXT_CHARS = re.compile(r"[가-힣ㄱ-ㅎㅏ-ㅣa-zA-Z぀-ヿ一-鿿]")

# 행동 묘사로 볼 낱말
STAGE_HINT = re.compile(
    r"윙크|눈을|눈웃음|웃|끄덕|갸웃|깜[빡박]|고개|손|표정|한숨|몸을"
    r"|wink|smil|nod|tilt|blink|shak|laugh|sigh|grin|ウインク|ウィンク|笑|うなず|首|眨|点头|歪头", re.I
)


def strip_stage_directions(text: str) -> str:
    """*...* 와 괄호 지문은 지우고, 麻雀(マージャン) 같은 병기는 남김"""
    def judge(m):
        inner = m.group(0)[1:-1]
        before = m.string[m.start() - 1] if m.start() else ""
        if re.match(r"[a-zA-Z぀-ヿ一-鿿]", before):
            return m.group(0)          # 외국어 바로 뒤에 붙은 괄호 = 병기
        if STAGE_HINT.search(inner) or re.search(r"[가-힣]", inner):
            return " "
        return m.group(0)

    text = re.sub(r"\*[^*\n]*\*", " ", text)
    return re.sub(r"\([^()]*\)|（[^（）]*）", judge, text)


def clean_response(response_text: str) -> str:
    response_text = _ALLOWED_OUTPUT_CHARS.sub(" ", response_text)
    response_text = re.sub(r"\s+", " ", response_text).strip()
    response_text = re.sub(r"\s+([,.?!。？！、])", r"\1", response_text)
    if not response_text or not _VALID_TEXT_CHARS.search(response_text):
        return "Say that again?"
    if response_text[-1] not in ".?!。？！":
        response_text += "."
    return response_text


# ==========================================
# 4. 날짜·시각 질문
# ==========================================
DATE_QUERY = re.compile(r"날짜|며칠|몇\s*월\s*몇\s*일|요일|오늘이\s*언제")
CLOCK_QUERY = re.compile(r"몇\s*시|현재\s*시각|현재\s*시간|지금\s*시간|시간\s*알려")
WEEKDAYS = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]


def format_date_time(now) -> tuple[str, str]:
    """datetime → ("2026년 12월 1일 화요일", "오후 10시 51분")"""
    date_text = f"{now.year}년 {now.month}월 {now.day}일 {WEEKDAYS[now.weekday()]}"
    clock_text = f"{'오전' if now.hour < 12 else '오후'} {now.hour % 12 or 12}시 {now.minute}분"
    return date_text, clock_text


# ==========================================
# 5. 동작 요청 해석 & 요청 순서 분해
# ==========================================
ACTION_NAMES = ["none", "look_left", "look_right", "nod", "shake", "tilt", "blink", "wink", "smile"]

_ACTION_PATTERNS = [
    (r"(왼쪽|왼편)(?!\s*눈).{0,10}(봐|보여|돌려)", "look_left"),
    (r"(오른쪽|오른편)(?!\s*눈).{0,10}(봐|보여|돌려)", "look_right"),
    (r"눈웃음|웃어\s*(봐|줘)", "smile"),
    (r"끄덕", "nod"),
    (r"도리도리|고개.*(저어|흔들)", "shake"),
    (r"갸웃|갸우뚱", "tilt"),
    (r"깜빡|깜박", "blink"),
]


def requested_action(user_text: str):
    """사용자가 직접 요청한 동작을 등장 순서와 횟수 그대로 반환 (없으면 None)"""
    found = []

    # 윙크를 하나씩 검사하고, 주변 문맥으로 좌우를 판별
    for match in re.finditer(r"윙크", user_text):
        start, end = match.span()
        before = user_text[max(0, start - 10):start]
        after = user_text[end:min(len(user_text), end + 10)]

        left = re.search(r"(왼\s*눈|왼쪽\s*눈)", before + after)
        right = re.search(r"(오른\s*눈|오른쪽\s*눈)", before + after)

        if left and right:
            left_pos = (before + after).find(left.group())
            right_pos = (before + after).find(right.group())
            action = "wink_left" if abs(left_pos - len(before)) < abs(right_pos - len(before)) else "wink_right"
        elif left:
            action = "wink_left"
        elif right:
            action = "wink_right"
        else:
            action = "wink"

        found.append((start, action))

    for pattern, action in _ACTION_PATTERNS:
        for match in re.finditer(pattern, user_text):
            found.append((match.start(), action))

    found.sort(key=lambda x: x[0])
    result = [action for _, action in found]
    return result or None


CLAUSE_BREAK = re.compile(
    r"(?<=[.!?？！])\s*|,\s*|(?<=고)\s+|(?<=면서)\s+|(?<=다음)\s+|(?<=다음에)\s+"
    r"|(?<=뒤에)\s+|(?<=후에)\s+|(?<=줘)\s+|(?<=해)\s+|(?<=봐)\s+"
)
# 혼자서는 뜻이 없는 연결어
FILLER = re.compile(r"(?:\s|한\s*번|두\s*번|더|다시|그리고|그|한|다음에?|뒤에?|후에?|해|줘|봐)+")


def split_sequence(text: str) -> list:
    """요청을 말한 순서대로 [("action", [동작...]), ("say", "말")] 로 나눔"""
    parts = []
    for clause in CLAUSE_BREAK.split(text):
        clause = clause.strip(" ,.!")
        if not clause:
            continue
        if FILLER.fullmatch(clause) and (not parts or parts[-1][0] == "action"):
            continue

        actions = requested_action(clause)
        kind, value = ("action", actions) if actions else ("say", clause)

        if parts and parts[-1][0] == kind:   # 같은 종류가 이어지면 합침
            joined = parts[-1][1] + value if kind == "action" else f"{parts[-1][1]} {value}"
            parts[-1] = (kind, joined)
        else:
            parts.append((kind, value))
    return parts


def to_command(text: str) -> str:
    """'시간을 알려준 다음에' 같은 조각을 '시간을 알려줘'로 다듬음"""
    text = re.sub(r"^(?:그리고|그\s*다음에?|한\s*(?:다음|뒤|후)에?)\s+", "", text)
    text = re.sub(r"\s*(?:그리고|그\s*다음에?)$", "", text)
    stripped = re.sub(r"\s*(?:다음|뒤|후)(?:에)?$", "", text)
    if stripped != text:
        text = re.sub(r"준$", "줘", stripped)
        text = re.sub(r"(말|얘기|이야기|소개|대답|인사|설명)\s*한$", r"\1해", text)
    text = re.sub(r"주고$", "줘", text)
    return re.sub(r"(?:하고|하면서)$", "해", text)


# ==========================================
# 6. 규칙 기반 동작 선택 (LLM을 한 번 더 부르지 않음)
# ==========================================
_GESTURE_RULES = [
    (re.compile(r"아니|싫어|안\s*돼|글쎄|별로|no\b|nope|いや|だめ|不要|不是", re.I), "shake"),
    (re.compile(r"[?？]|뭐지|그런가|어떨까|왜\b|何|かな|吗|呢", re.I), "tilt"),
    (re.compile(r"(?<![가-힣])응|그래|맞아|좋아|알았|오케이|ok\b|okay|yes|うん|はい|そう|好|对", re.I), "nod"),
    (re.compile(r"후후|히히|헤헤|ㅋ|ㅎㅎ|장난|비밀|ふふ|へへ|嘿", re.I), "wink"),
    (re.compile(r"하하|좋았|최고|이겼|쯔모|화료|고마워|ありがと|やった|太好了|谢谢", re.I), "smile"),
    (re.compile(r"어\?|헉|앗|깜짝|진짜\?|정말\?|えっ|まさか|啊", re.I), "blink"),
    (re.compile(r"음+\.|흠+|생각|고민|그러니까|うーん|えーと|嗯", re.I), "look_right"),
]


def pick_gesture_by_rule(reply: str, emotion: str = "neutral", rng=random) -> list:
    """대사와 기분만 보고 동작 고르기. 해당 없으면 기분에 따라 가끔 기본 동작."""
    hits = [action for pattern, action in _GESTURE_RULES if pattern.search(reply)]
    if hits:
        # 먼저 걸린 규칙 우선, 같은 문장에 여러 개면 가끔 두 번째도 사용
        return [hits[0]] if len(hits) == 1 or rng.random() < 0.7 else [hits[1]]
    fallback = {"happy": ["smile", "wink"], "bored": ["look_left", "blink"],
                "annoyed": ["look_left", "shake"], "neutral": ["blink"]}.get(emotion, ["blink"])
    return [rng.choice(fallback)] if rng.random() < 0.5 else []
