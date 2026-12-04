"""마작 시뮬레이터(static/mahjong.html) ↔ 카샤 연결용 함수 (모델 없이 동작 → 단위 테스트 가능)

시뮬레이터가 보내는 질문 텍스트 예:
    [리치마작 일인 연습 3/18순]
    손패(13): 11578m233p13889s
    쯔모: 5m
    ...

여기서 손패와 쯔모패를 읽어, "실제로 가진 패만" 고를 수 있는 GBNF 문법을 만듭니다.
→ 카샤(LLM)는 문법 밖의 글자를 아예 생성할 수 없으므로, 없는 패를 버리는 무효 수가 0이 됩니다.
"""

import re

SUITS = "mpsz"

MAHJONG_SYSTEM_PROMPT = (
    "너는 리치마작·중국마작·미국마작을 가리지 않고 잘 두는 승부사 카샤야. 지금은 혼자서 패를 만드는 연습 중이야.\n"
    "표기: m=만수 p=통수 s=삭수, z=자패(1동 2남 3서 4북 5백 6발 7중). 예: 123m = 1만 2만 3만.\n"
    "목표는 가장 빨리 4몸통 1머리(또는 치또이츠·국사무쌍)를 완성하는 것.\n"
    "자패(z)는 연속된 숫자(슌쯔)를 만들 수 없어서, 같은 패가 1장뿐이면 거의 쓸모가 없어. 이런 자패부터 버려.\n"
    "이어질 수 있는 패(연속된 숫자, 같은 패 2장)는 남겨.\n"
    "'버림 후보 분석'이 주어지면 그 계산을 믿어. 샹텐이 낮은 후보를 고르고, 샹텐이 같으면 유효패가 많은 후보를 골라.\n"
    "\"버림: 패\" 형식으로만 답해."
)


def parse_tiles(text: str) -> list[str]:
    """'11578m233p' → ['1m','1m','5m','7m','8m','2p','3p','3p'] (0은 적5 → 5)"""
    tiles = []
    for nums, suit in re.findall(r"([0-9]+)([mpsz])", text):
        for d in nums:
            n = 5 if d == "0" and suit != "z" else int(d)
            if (suit == "z" and 1 <= n <= 7) or (suit != "z" and 1 <= n <= 9):
                tiles.append(f"{n}{suit}")
    return tiles


def parse_simulator_prompt(prompt: str):
    """질문 텍스트에서 손패(13장)와 쯔모패를 읽음. 형식이 다르면 None."""
    # "11578m233p" 와 "1m 1m 5m ... 1z(동)" 두 표기 모두 지원
    hand_m = re.search(r"손패\(\d+\)\s*:\s*([^\n]+)", prompt)
    draw_m = re.search(r"쯔모\s*:\s*([0-9][mpsz])", prompt)
    if not hand_m or not draw_m:
        return None
    hand = parse_tiles(hand_m.group(1))
    drawn = parse_tiles(draw_m.group(1))
    if not hand or len(drawn) != 1:
        return None
    return {"hand": hand, "drawn": drawn[0]}


# ---------- 화료 판정 ----------
# LLM은 14장이 화료형인지 계산하지 못하므로(그래서 '쯔모'를 남발함) 서버가 직접 판정합니다.
_YAOCHU = ["1m", "9m", "1p", "9p", "1s", "9s", "1z", "2z", "3z", "4z", "5z", "6z", "7z"]


def _to_counts(tiles):
    counts = {}
    for t in tiles:
        counts[t] = counts.get(t, 0) + 1
    return counts


def _can_form_sets(counts) -> bool:
    """남은 패가 전부 몸통(커쯔·슌쯔)으로 나뉘는지"""
    tile = next((t for t in sorted(counts, key=lambda t: (SUITS.index(t[1]), int(t[0]))) if counts[t]), None)
    if tile is None:
        return True
    n, suit = int(tile[0]), tile[1]
    if counts[tile] >= 3:                                         # 커쯔
        counts[tile] -= 3
        ok = _can_form_sets(counts)
        counts[tile] += 3
        if ok:
            return True
    nxt, nxt2 = f"{n + 1}{suit}", f"{n + 2}{suit}"
    if suit != "z" and counts.get(nxt, 0) and counts.get(nxt2, 0):   # 슌쯔
        for t in (tile, nxt, nxt2):
            counts[t] -= 1
        ok = _can_form_sets(counts)
        for t in (tile, nxt, nxt2):
            counts[t] += 1
        return ok
    return False


def is_agari(tiles) -> bool:
    """14장이 화료형인지 (4몸통 1머리 / 치또이츠 / 국사무쌍). 역 유무는 보지 않음(1단계 규칙)."""
    if len(tiles) != 14:
        return False
    counts = _to_counts(tiles)
    if sum(1 for c in counts.values() if c == 2) == 7:                         # 치또이츠
        return True
    if set(counts) == set(_YAOCHU) and sorted(counts.values()).count(2) == 1:  # 국사무쌍
        return True
    for pair in [t for t, c in counts.items() if c >= 2]:                     # 일반형
        counts[pair] -= 2
        ok = _can_form_sets(counts)
        counts[pair] += 2
        if ok:
            return True
    return False


def build_discard_grammar(tiles=None, allow_tsumo: bool = True) -> str:
    """버릴 수 있는 패 목록 → GBNF 문법.
    tiles 가 없으면(질문 형식을 못 읽음) 모든 패 허용.
    allow_tsumo=False 면 "쯔모"를 문법에서 빼서 아예 말할 수 없게 함."""
    head = 'root ::= "쯔모" | "버림: " tile' if allow_tsumo else 'root ::= "버림: " tile'
    if tiles:
        unique = sorted(set(tiles), key=lambda t: (SUITS.index(t[1]), int(t[0])))
        choices = " | ".join(f'"{t}"' for t in unique)
        return f"{head}\ntile ::= {choices}"
    return f'{head}\ntile ::= [1-9] [mps] | [1-7] "z"'


def parse_model_answer(text: str):
    """LLM 출력 → {"type": "tsumo"} | {"type": "discard", "tile": "9s"} | None"""
    text = (text or "").strip()
    if text.startswith("쯔모"):
        return {"type": "tsumo"}
    m = re.search(r"([1-9])\s*([mpsz])", text)
    if m:
        return {"type": "discard", "tile": f"{m.group(1)}{m.group(2)}"}
    return None


def to_simulator_answer(action) -> str:
    """시뮬레이터가 그대로 해석할 수 있는 답 문자열"""
    if not action:
        return ""
    return "쯔모" if action["type"] == "tsumo" else f"버림: {action['tile']}"


# ==========================================
# 대국 반응 (시뮬레이터 이벤트 → 카샤가 위젯에서 말함)
# ==========================================
# priority: 같은 순간에 여러 반응이 쌓이면 높은 것 하나만 말함
REACTIONS = {
    "good_start": {"priority": 1, "action": ["smile"], "lines": [
        "오, 이번 배패 괜찮은데? 빨리 끝내 볼까.",
        "흐흥, 패가 좋아. 오늘은 운이 따르는 날인가?"]},
    "bad_start": {"priority": 1, "action": ["shake"], "lines": [
        "뭐야? 쓰레기 패잖아!? 이걸로 게임을 어떻게 진행하라는 거야?",
        "하아... 이 배패는 좀 너무하잖아.",
        "콜라라도 마셔야 이 패를 견디겠어.",
        "이 배패를 준 신한테 콜라를 뿌리고 싶어."]},
    "tenpai": {"priority": 2, "action": ["wink"], "lines": [
        "리치! 이건 승부수야, 다들 긴장하는게 좋을 걸?",
        "텐파이야. 이제 한 장만 오면 돼.",
        "후후, 다 왔어. 기다리는 패만 와라.",
        "텐파이다아! 심장이 터질 것 같아!"]},
    "tenpai_lost": {"priority": 1, "action": ["tilt"], "lines": [
        "아. 실수했네. 다음에 만회한다!",
        "어라, 텐파이가 풀려 버렸네...",
        "음, 방금 건 좀 아까웠다.",
        "내가 내 손으로 텐파이를 부쉈어?!"]},
    "win": {"priority": 3, "action": ["smile"], "lines": [
        "내가 이길 거라 생각 안 한 거야? 운도 실력이지!",
        "와아. 또 이겼네. 정말 생각지도 못했는데. 운이 좋았지, 뭐.",
        "쯔모! 이 맛에 마작 하는 거지.",
        "쯔모오오! 인생 건 보람이 있다!"]},
    "win_chiitoi": {"priority": 3, "action": ["wink"], "lines": [
        "치또이츠 쯔모! 짝 맞추기는 내 특기라고.",
        "일곱 쌍 완성! 후후, 예쁘게 끝났네."]},
    "win_kokushi": {"priority": 4, "action": ["smile"], "lines": [
        "국사무쌍?! 역만이야, 역만! 오늘 콜라는 내가 쏜다!"]},
    "draw_tenpai": {"priority": 2, "action": ["look_left"], "lines": [
        "텐파이까진 갔는데... 아쉽네.",
        "한 장만 더 왔으면 됐는데!"]},
    "draw_noten": {"priority": 2, "action": ["shake"], "lines": [
        "유국이네. 이번 판은 운이 없었어.",
        "흥, 패가 안 붙었을 뿐이야. 다음엔 다를걸.",
        "말도 안 돼... 내 인생 18순이 날아갔어."]},
    # ----- 판 중간 (수다): 시뮬레이터가 '수다 정도' 설정에 맞춰 가끔만 보냄 -----
    "progress": {"priority": 1, "action": ["smile"], "lines": [
        "왔다 왔다! 이 패가 내 인생을 구한다!",
        "좋아, 붙었어! 콜라 한 모금 각이야!",
        "크흐흐, 이 맛에 사는 거지!"]},
    "regress": {"priority": 1, "action": ["shake"], "lines": [
        "아아악! 방금 뭘 버린 거야, 나?!",
        "내 손이 미쳤어... 아니, 원래 미쳤지.",
        "괜찮아, 괜찮아... 안 괜찮아!"]},
    "stuck": {"priority": 0, "action": ["look_left"], "lines": [
        "왜! 왜 안 붙는 건데!",
        "패산이 날 미워해. 확실해.",
        "콜라 없이는 이 지옥을 못 버텨..."]},
    "last_turns": {"priority": 1, "action": ["tilt"], "lines": [
        "끝나간다... 하지만 난 포기 안 해!",
        "마지막까지 간다! 마작에 인생 걸었다고!"]},
}

# 버림 선언: {t} 자리에 읽는 이름("동", "일만", "칠삭"...)이 들어감. 카샤가 직접 둘 때만 사용
DISCARD_TEMPLATES = [
    "{t}! 잘 가라, 넌 내 인생에 필요 없어!",
    "{t} 버린다! 미련 따윈 콜라에 말아 먹었어!",
]
DISCARD_PRIORITY = 0
_NUM_KO = "일이삼사오육칠팔구"
_SUIT_KO = {"m": "만", "p": "통", "s": "삭"}
_HONOR_KO = "동남서북백발중"
ALL_TILES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + [f"{n}z" for n in range(1, 8)]


def tile_spoken(tile: str) -> str:
    """'1m' → '일만', '7s' → '칠삭', '1z' → '동' (말로 읽는 이름)"""
    n, suit = int(tile[0]), tile[1]
    return _HONOR_KO[n - 1] if suit == "z" else _NUM_KO[n - 1] + _SUIT_KO[suit]

# 기분에 반영할 말 (character_state 의 긍정/부정 단어 목록을 그대로 활용)
REACTION_MOOD_TEXT = {"win": "쯔모 승리", "win_chiitoi": "쯔모 승리", "win_kokushi": "쯔모 승리 최고",
                      "draw_noten": "패배"}


def all_reaction_lines() -> list[str]:
    """미리 음성을 만들어 둘 모든 대사 (버림 선언 34패 × 문장틀 포함)"""
    lines = [line for r in REACTIONS.values() for line in r["lines"]]
    lines += [tpl.format(t=tile_spoken(t)) for t in ALL_TILES for tpl in DISCARD_TEMPLATES]
    return lines


def pick_reaction(event: str, rng=None, tile: str = None):
    """이벤트 이름 → {"event", "text", "action", "priority"} (모르는 이벤트면 None)
    event == "discard" 이면 tile("1z" 등)이 꼭 있어야 함"""
    import random as _random
    rng = rng or _random
    if event == "discard":
        if not tile or not re.fullmatch(r"[1-9][mps]|[1-7]z", tile):
            return None
        return {"event": event, "text": rng.choice(DISCARD_TEMPLATES).format(t=tile_spoken(tile)),
                "action": ["nod"], "priority": DISCARD_PRIORITY}
    spec = REACTIONS.get(event)
    if not spec:
        return None
    return {"event": event, "text": rng.choice(spec["lines"]),
            "action": list(spec["action"]), "priority": spec["priority"]}


class ReactionQueue:
    """시뮬레이터가 보낸 반응을 위젯이 가져갈 때까지 보관.
    위젯이 대사를 말하는 동안 쌓인 반응 중 '가장 중요한 최신 것' 하나만 말하고 나머지는 버림
    (대국은 계속 진행되므로 지난 상황에 뒤늦게 반응하지 않게)."""

    def __init__(self, max_age: float = 8.0):
        import threading as _threading
        self.max_age = max_age
        self._items = []
        self._lock = _threading.Lock()

    def push(self, item: dict, now: float):
        with self._lock:
            self._items.append((now, item))
            self._items = self._items[-20:]

    def pop(self, now: float):
        with self._lock:
            fresh = [(t, it) for t, it in self._items if now - t <= self.max_age]
            self._items = []
        if not fresh:
            return None
        return max(fresh, key=lambda x: (x[1].get("priority", 0), x[0]))[1]


# ==========================================
# 샹텐·유효패 계산 (static/mahjong.html 의 JS 계산과 같은 방식)
#   카샤가 "남길 패 / 버릴 패"를 못 가리는 문제 → 계산은 서버가 하고,
#   카샤는 실력 단계에 맞는 좋은 후보 안에서만 고르게 함
# ==========================================
from functools import lru_cache as _lru_cache

TILE_INDEX = {t: (SUITS.index(t[1]) * 9 + int(t[0]) - 1) for t in ALL_TILES}
INDEX_TILE = {i: t for t, i in TILE_INDEX.items()}
_YAOCHU_IDX = [TILE_INDEX[t] for t in _YAOCHU]


def _prune(options):
    uniq = set(options)
    return tuple(sorted(b for b in uniq
                        if not any(a != b and a[2] == b[2] and a[0] >= b[0] and a[1] >= b[1] for a in uniq)))


@_lru_cache(maxsize=200_000)
def _suit_options(counts: tuple, honor: bool):
    """한 수트에서 가능한 (몸통, 타쯔, 머리) 조합 (나빠질 수밖에 없는 조합은 제거)"""
    a = list(counts)
    n = len(a)
    found = []

    def rec(i, m, t, p):
        while i < n and a[i] == 0:
            i += 1
        if i >= n:
            found.append((m, min(t, 8), p))
            return
        if a[i] >= 3:
            a[i] -= 3; rec(i, m + 1, t, p); a[i] += 3
        if not honor and i <= n - 3 and a[i + 1] and a[i + 2]:
            a[i] -= 1; a[i + 1] -= 1; a[i + 2] -= 1
            rec(i, m + 1, t, p)
            a[i] += 1; a[i + 1] += 1; a[i + 2] += 1
        if a[i] >= 2:
            a[i] -= 2
            if not p:
                rec(i, m, t, 1)
            rec(i, m, t + 1, p)
            a[i] += 2
        if not honor and i <= n - 2 and a[i + 1]:
            a[i] -= 1; a[i + 1] -= 1; rec(i, m, t + 1, p); a[i] += 1; a[i + 1] += 1
        if not honor and i <= n - 3 and a[i + 2]:
            a[i] -= 1; a[i + 2] -= 1; rec(i, m, t + 1, p); a[i] += 1; a[i + 2] += 1
        a[i] -= 1; rec(i, m, t, p); a[i] += 1

    rec(0, 0, 0, 0)
    return _prune(found)


def _shanten_normal(c) -> int:
    acc = ((0, 0, 0),)
    for start, length, honor in ((0, 9, False), (9, 9, False), (18, 9, False), (27, 7, True)):
        opts = _suit_options(tuple(c[start:start + length]), honor)
        nxt = [(x[0] + y[0], min(x[1] + y[1], 8), x[2] + y[2]) for x in acc for y in opts if x[2] + y[2] <= 1]
        acc = _prune(nxt)
    return min(8 - 2 * m - min(t, 4 - m) - p for m, t, p in acc)


@_lru_cache(maxsize=500_000)
def shanten(counts: tuple) -> int:
    """34칸 장수 → 샹텐 (0 = 텐파이, -1 = 화료). 일반형·치또이츠·국사 중 가장 낮은 값"""
    pairs = sum(1 for x in counts if x >= 2)
    kinds = sum(1 for x in counts if x >= 1)
    chiitoi = 6 - pairs + max(0, 7 - kinds)
    y_kinds = sum(1 for i in _YAOCHU_IDX if counts[i] >= 1)
    y_pair = 1 if any(counts[i] >= 2 for i in _YAOCHU_IDX) else 0
    kokushi = 13 - y_kinds - y_pair
    return min(_shanten_normal(counts), chiitoi, kokushi)


def to_counts(tiles) -> list:
    c = [0] * 34
    for t in tiles:
        c[TILE_INDEX[t]] += 1
    return c


def analyze_discards(tiles14, visible_tiles):
    """14장에서 각 패를 버렸을 때의 샹텐·유효패(남은 장수 기준). 좋은 순으로 정렬.
    visible_tiles: 내 눈에 보이는 패 전부(손패 14장 + 버림패)"""
    counts = to_counts(tiles14)
    visible = to_counts(visible_tiles)
    results = []
    for d in range(34):
        if not counts[d]:
            continue
        counts[d] -= 1
        base = shanten(tuple(counts))
        ukeire = 0
        for t in range(34):
            left = 4 - visible[t]
            if left <= 0:
                continue
            counts[t] += 1
            if shanten(tuple(counts)) < base:
                ukeire += left
            counts[t] -= 1
        counts[d] += 1
        results.append({"discard": INDEX_TILE[d], "shanten": base, "ukeire": ukeire})

    def junk(i):        # 같으면 자패 → 노두패 → 중장패 순으로 버림 (JS와 같은 기준)
        return 0 if i >= 27 else 1 if i % 9 in (0, 8) else 2
    results.sort(key=lambda r: (r["shanten"], -r["ukeire"], junk(TILE_INDEX[r["discard"]]), TILE_INDEX[r["discard"]]))
    return results


# ---------- 실력 단계 ----------
# 강함: 최선 수(샹텐·유효패가 최고와 같은 패)만
# 보통: 샹텐은 절대 후퇴하지 않고, 유효패가 최선의 75% 이상인 후보 중 최대 3개
SKILL_LEVELS = {
    "strong": {"label": "강함", "ratio": 1.0, "max": 99},
    "normal": {"label": "보통", "ratio": 0.75, "max": 3},
}


def allowed_discards(analysis, skill: str = "normal") -> list:
    """실력 단계에 맞는, 카샤가 고를 수 있는 버림 패 목록 (좋은 순)"""
    if not analysis:
        return []
    cfg = SKILL_LEVELS.get(skill, SKILL_LEVELS["normal"])
    best = analysis[0]
    if cfg["ratio"] >= 1.0:
        return [r["discard"] for r in analysis if r["shanten"] == best["shanten"] and r["ukeire"] == best["ukeire"]]
    picked = [r["discard"] for r in analysis
              if r["shanten"] == best["shanten"] and r["ukeire"] >= best["ukeire"] * cfg["ratio"]]
    return picked[:cfg["max"]]


def parse_discards_line(prompt: str) -> list:
    m = re.search(r"버림패\s*:\s*([^\n]+)", prompt)
    return parse_tiles(m.group(1)) if m else []
