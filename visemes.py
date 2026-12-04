"""TTS의 단어 시각 정보와 글자를 이용해 입 모양 시간표를 만듭니다.

모양: "A"(아) "I"(이·에) "O"(오·우) "closed"(다묾) "auto"(글자로 알 수 없음 -> 음량만 사용)
"""

# 한글 중성 번호 -> 입 모양 (ㅏ0 ㅐ1 ... ㅣ20)
_KO_VOWEL = {**dict.fromkeys([0, 2, 4, 6, 9, 14], "A"),
             **dict.fromkeys([1, 3, 5, 7, 18, 19, 20], "I"),
             **dict.fromkeys([8, 10, 11, 12, 13, 15, 16, 17], "O")}
_KO_LIP_INITIAL = {6, 7, 8, 17}               # ㅁ ㅂ ㅃ ㅍ
_KO_LIP_FINAL = {10, 14, 16, 17, 18, 26}      # ㄻ ㄿ ㅁ ㅂ ㅄ ㅍ 받침

# 일본어 가나 (가타카나는 히라가나로 바꿔서 검사)
_JA = {**dict.fromkeys("あぁかがさざただなはばぱまやゃらわゎ", "A"),
       **dict.fromkeys("いぃきぎしじちぢにひびぴみりえぇけげせぜてでねへべぺめれ", "I"),
       **dict.fromkeys("うぅくぐすずつづぬふぶぷむゆゅるおぉこごそぞとどのほぼぽもよょろをゔ", "O")}

_LATIN = {"a": "A", "e": "I", "i": "I", "y": "I", "o": "O", "u": "O"}


def word_shapes(word: str) -> list:
    """단어 하나를 [(모양, 길이 비중), ...] 으로 바꿈"""
    shapes = []
    for ch in word:
        code = ord(ch)
        if 0xAC00 <= code <= 0xD7A3:                      # 한글 음절
            index = code - 0xAC00
            initial, vowel, final = index // 588, (index % 588) // 28, index % 28
            if initial in _KO_LIP_INITIAL:
                shapes.append(("closed", 0.35))
            shapes.append((_KO_VOWEL[vowel], 1.0))
            if final in _KO_LIP_FINAL:
                shapes.append(("closed", 0.35))
            continue

        if 0x30A1 <= code <= 0x30F6:                      # 가타카나 -> 히라가나
            ch = chr(code - 0x60)
        if ch in "んっ":
            shapes.append(("closed", 0.6))
        elif ch in "ゃゅょぁぃぅぇぉゎ" and shapes:           # 작은 글자는 앞 소리를 바꿈
            shapes[-1] = (_JA[ch], shapes[-1][1])
        elif ch == "ー" and shapes:
            shapes.append(shapes[-1])
        elif ch in _JA:
            shapes.append((_JA[ch], 1.0))
        elif ch.lower() in _LATIN:
            shapes.append((_LATIN[ch.lower()], 1.0))
        elif ch.lower() in "mbp":
            shapes.append(("closed", 0.35))
        elif ch.isdigit() or 0x4E00 <= code <= 0x9FFF:    # 숫자·한자
            shapes.append(("auto", 1.0))
    return shapes


def build_timeline(words: list, base: float = 0.0) -> list:
    """[(시작초, 길이초, 단어)] -> [[시작, 끝, 모양]]. 단어 시간을 글자 비중대로 나눔"""
    timeline = []
    for offset, duration, word in words:
        shapes = word_shapes(word)
        total = sum(weight for _, weight in shapes)
        if not total:
            continue
        start = base + offset
        for shape, weight in shapes:
            end = start + duration * weight / total
            timeline.append([round(start, 3), round(end, 3), shape])
            start = end
    return timeline
