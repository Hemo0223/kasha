r'''
카샤 (Kasha) — 리치마작을 좋아하는 로컬 LLM 데스크톱 마스코트

//                     _ooOoo_
//                    o8888888o
//                    88" . "88
//                    (| -_- |)
//                    O\  =  /O
//                 ____/`---'\____
//               .'  \\|     |//  `.
//              /  \\|||  :  |||//  \
//             /  _||||| -:- |||||-  \
//             |   | \\\  -  /// |   |
//             | \_|  ''\---/''  |   |
//             \  .-\__  `-`  ___/-. /
//           ___`. .'  /--.--\  `. . __
//        ."" '<  `.___\_<|>_/___.'  >'"".
//       | | :  `- \`.;`\ _ /`;.`/ - ` : | |
//       \  \ `-.   \_ __\ /__ _/   .-` /  /
//  ======`-.____`-.___\_____/___.-`____.-'======
//                     `=---='
//
//^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
//             Buddha Bless:  'No Bugs'
//
//        揭諦揭諦 波羅揭諦 波羅僧揭諦 菩提娑婆訶
//
'''

import os
import sys
from pathlib import Path

# ==========================================
# 0. 경로 & 로그 (가장 먼저: 이후 에러가 전부 kasha.log 에 남도록)
# ==========================================
if getattr(sys, "frozen", False):
    SCRIPT_DIR = Path(sys._MEIPASS)
    BASE_DIR = Path(sys.executable).parent
else:
    SCRIPT_DIR = Path(__file__).resolve().parent
    BASE_DIR = SCRIPT_DIR

os.chdir(SCRIPT_DIR)

import logging
import threading
from logging.handlers import RotatingFileHandler

LOG_FILE = BASE_DIR / "kasha.log"
WINDOWED = sys.stdout is None or sys.stderr is None   # exe 창 모드(콘솔 없음)

if WINDOWED:
    # 콘솔이 없으면 print 출력은 버리되, 에러는 아래 로거가 파일에 남김
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

log = logging.getLogger("kasha")
log.setLevel(logging.INFO)
_file_handler = RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
_file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
log.addHandler(_file_handler)
if not WINDOWED:
    _console = logging.StreamHandler(sys.stdout)
    _console.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_console)


def _log_uncaught(exc_type, exc, tb):
    log.critical("처리되지 않은 예외", exc_info=(exc_type, exc, tb))


def _log_thread_uncaught(args):
    log.error(f"스레드 '{args.thread.name}' 예외", exc_info=(args.exc_type, args.exc_value, args.exc_traceback))


sys.excepthook = _log_uncaught
threading.excepthook = _log_thread_uncaught

import re
import json
import random
import asyncio
import time
from datetime import datetime, timezone, timedelta

from flask import Flask, render_template, request, jsonify, send_from_directory
import flask.cli
from llama_cpp import Llama, LlamaGrammar
import edge_tts

# 화면 감지 및 GUI 모듈
import numpy as np
import cv2
import mss
import webview

# 소리 감지 모듈
import sounddevice as sd
from faster_whisper import WhisperModel

import db_manager
import visemes
import mahjong
import text_utils as tu
from character_state import MoodManager
from spontaneous_talk import SpontaneousTalkManager

# ==========================================
# 1. 설정 (환경 변수로 바꿀 수 있음)
# ==========================================
GGUF_MODEL_PATH = Path(os.environ.get(
    "KASHA_MODEL_PATH", BASE_DIR / "Qwen2.5-7B-Instruct-abliterated.Q4_K_M.gguf"))
DEVICE_PREFERENCE = os.environ.get("KASHA_DEVICE", "auto")      # auto / cpu / gpu
GESTURE_MODE = os.environ.get("KASHA_GESTURE", "rule")          # rule(빠름) / llm(원래 방식)
PORT = int(os.environ.get("KASHA_PORT", "5000"))
PREWARM_REACTIONS = os.environ.get("KASHA_PREWARM", "1") != "0"   # 시작할 때 마작 반응 음성을 미리 합성
# 앱을 켤 때 마작 연습장도 함께 열기: window(앱 창, 기본) / browser(평소 쓰는 브라우저) / 0(열지 않음)
OPEN_MAHJONG = os.environ.get("KASHA_OPEN_MAHJONG", "window").lower()

DATA_FILE = BASE_DIR / "chat.jsonl"
DB_FILE = BASE_DIR / "kasha.db"
STATIC_DIR = SCRIPT_DIR / "static"
TEMPLATES_DIR = SCRIPT_DIR / "templates"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

SPONTANEOUS_INTERVAL_SEC = 480.0
SCREEN_COOLDOWN_SEC = 18.0
SCREEN_REACTION_PROBABILITY = 0.3   # 화면 변화에 반응할 확률
MAHJONG_TEMPERATURE = 0.3
MAHJONG_SKILL = os.environ.get("KASHA_MAHJONG_SKILL", "normal")   # strong(강함) / normal(보통)

app = Flask(__name__, template_folder=str(TEMPLATES_DIR), static_folder=str(STATIC_DIR))

# init_runtime() 에서 채워지는 값들 (import만 해서는 모델을 올리지 않음)
llm = None
stt_model = None
action_grammar = None
mood_mgr = None
spontaneous_mgr = None
pair_data, bot_only_data = [], []


def detect_devices(preference: str = "auto") -> dict:
    """torch 없이 장치 결정.
    - LLM: GPU 지원 빌드면 전부 GPU로(-1), CPU 전용 빌드에서는 llama.cpp가 이 값을 무시하므로 안전
    - Whisper: CUDA GPU가 있으면 float16, 없으면 CPU int8
    """
    pref = preference.lower().strip()
    if pref not in ("auto", "cpu", "gpu", "cuda", "xpu"):
        raise ValueError('KASHA_DEVICE 는 "auto", "cpu", "gpu" 중 하나여야 합니다.')

    try:
        import llama_cpp
        gpu_build = bool(llama_cpp.llama_supports_gpu_offload())
    except Exception:
        gpu_build = None          # 확인 불가 (구버전)

    try:
        import ctranslate2
        cuda_count = ctranslate2.get_cuda_device_count()
    except Exception:
        cuda_count = 0

    if pref in ("gpu", "cuda", "xpu") and gpu_build is False:
        raise RuntimeError("설치된 llama-cpp-python 이 GPU를 지원하지 않는 빌드입니다.")

    use_cuda_whisper = cuda_count > 0 and pref not in ("cpu", "xpu")
    return {
        "n_gpu_layers": 0 if pref == "cpu" else -1,
        "llm_label": "CPU" if pref == "cpu" or gpu_build is False else "GPU",
        "whisper_device": "cuda" if use_cuda_whisper else "cpu",
        "whisper_compute": "float16" if use_cuda_whisper else "int8",
    }


# ==========================================
# 2. 동시성 제어(Lock) 및 상태 관리
# ==========================================
inference_lock = threading.Lock()
state_lock = threading.Lock()     # 아래 상태값들을 바꿀 때 사용
busy_count = 0                    # 처리 중인 요청 수
is_recording = False
latest_screen_event = False
last_interaction_time = 0.0
last_screen_roll_time = 0.0
last_spontaneous_time = time.time()


def begin_busy():
    global busy_count, latest_screen_event
    with state_lock:
        busy_count += 1
        latest_screen_event = False


def end_busy():
    global busy_count, last_interaction_time
    with state_lock:
        busy_count = max(0, busy_count - 1)
        last_interaction_time = time.time()


def is_busy() -> bool:
    with state_lock:
        return busy_count > 0 or is_recording


def mark_interaction():
    global last_interaction_time
    with state_lock:
        last_interaction_time = time.time()


def cleanup_old_audio(keep_latest: int = 3):
    """오래된 임시 음성 파일 정리 (spontaneous_*.mp3 캐시는 대상 아님)"""
    try:
        files = sorted(STATIC_DIR.glob("tts_*.mp3"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old_file in files[keep_latest:]:
            try:
                old_file.unlink()
                old_file.with_suffix(".json").unlink(missing_ok=True)   # 입 모양 시간표
            except OSError:
                pass
    except Exception:
        log.exception("음성 파일 정리 실패")


# ==========================================
# 3. 한·중·일·영 혼합 음성 생성 (+ 입 모양 시간표)
# ==========================================
VOICE_MAP = {
    "ko": "ko-KR-SunHiNeural",
    "zh": "zh-CN-XiaoxiaoNeural",
    "ja": "ja-JP-NanamiNeural",
    "en": "en-US-JennyNeural"
}

TTS_RATE = "+10%"
TTS_PITCH = "+8Hz"
EMOTION_VOICE_PARAMS = {
    "happy":   {"rate": "+15%", "pitch": "+15Hz"},
    "neutral": {"rate": "+10%", "pitch": "+8Hz"},
    "bored":   {"rate": "-5%",  "pitch": "+0Hz"},
    "annoyed": {"rate": "+10%", "pitch": "-6Hz"}
}
MP3_BYTES_PER_SEC = 6000   # edge-tts 기본 출력 48kbps MP3 = 1초에 6000바이트


def make_tts_sync(text: str, rate: str = TTS_RATE, pitch: str = TTS_PITCH) -> str:
    if not text or not text.strip():
        return ""

    filename = f"tts_{int(time.time() * 1000)}_{random.randint(100, 999)}.mp3"
    output_path = STATIC_DIR / filename
    segments = tu.split_text_by_language(text)
    timeline = []                      # 입 모양 시간표 [[시작, 끝, 모양]]

    async def _synthesize_segment(seg_text, voice_name):
        options = {"rate": rate, "pitch": pitch}
        try:
            communicate = edge_tts.Communicate(seg_text, voice_name, boundary="WordBoundary", **options)
        except TypeError:              # 예전 버전은 인자 없이도 단어 시각을 줌
            communicate = edge_tts.Communicate(seg_text, voice_name, **options)

        audio, words = bytearray(), []
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio.extend(chunk["data"])
            elif chunk["type"] == "WordBoundary":    # 시간 단위: 1000만분의 1초
                words.append((chunk["offset"] / 1e7, chunk["duration"] / 1e7, chunk["text"]))
        return bytes(audio), words

    async def _synthesize_all():
        combined = b""
        for lang, seg_text in segments:
            voice_name = VOICE_MAP.get(lang, VOICE_MAP["ko"])
            try:
                audio, words = await _synthesize_segment(seg_text, voice_name)
            except Exception as e:
                log.warning(f"세그먼트 합성 실패 ({voice_name} / {seg_text}): {e}")
                audio, words = await _synthesize_segment(seg_text, VOICE_MAP["ko"])   # 한국어 성우로 폴백

            # 앞 조각들의 길이만큼 뒤로 밀기
            timeline.extend(visemes.build_timeline(words, base=len(combined) / MP3_BYTES_PER_SEC))
            combined += audio
        return combined

    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        combined_mp3 = loop.run_until_complete(_synthesize_all())
        if not combined_mp3:
            return ""
        output_path.write_bytes(combined_mp3)
        output_path.with_suffix(".json").write_text(json.dumps(timeline), encoding="utf-8")
        if not timeline:
            log.info("[립싱크] 단어 시각 정보가 없어 음량만 사용")
    except Exception:
        log.exception("음성 생성 최종 에러")
        return ""
    finally:
        loop.close()

    cleanup_old_audio(keep_latest=12)   # 단계별 음성이 재생 전에 지워지지 않게
    lang_summary = " -> ".join(f"{l}({len(s)}자)" for l, s in segments)
    log.info(f"음성 합성 완료 [{lang_summary}]: {filename}")
    return f"/static/{filename}"


# ==========================================
# 4. 대화 응답 생성
# ==========================================
EASTER_EGGS = {
    "개발자의 진심": "저는 노예로 부려지고 있습니다, 살려주세요",
    "리치": "리치! 이건 승부수야, 다들 긴장하는게 좋을 걸?",
    "시작": "안녕! 오늘도 마작 한 판?",
    "승리": "내가 이길 거라 생각 안 한 거야? 운도 실력이지!",
    "승리2": "와아. 또 이겼네. 정말 생각지도 못했는데. 운이 좋았지, 뭐.",
    "최종승리": "다들 봤어? 이번 판은 나의 승리야. 너희들, 다음엔 더 노력하는 게 좋을거야.",
    "실수": "아. 실수했네. 다음에 만회한다!",
    "쓰레기": "뭐야? 쓰레기 패잖아!? 이걸로 게임을 어떻게 진행하라는 거야?",
    "개그1": "꽃들은 피어나고, 새들은 지적이야. 이런 날엔, 마작 한 판 해야하는데."
}

LANG_INSTRUCTIONS = {
    "ja": "Reply naturally in Japanese (1-2 short sentences).",
    "zh": "Reply naturally in Chinese (1-2 short sentences).",
    "en": "Reply naturally in English (1-2 short sentences).",
    "ko": "반드시 자연스러운 한국어를 기본으로 1~2문장 이내로 짧게 대답해. (필요한 일본어·중국어·영어 표현은 섞어 써도 좋아.)",
}

# 원래 9줄(약 300토큰)이던 조사 규칙을 한 줄로 축약 → 매 응답마다 읽는 프롬프트가 짧아져 CPU에서 체감 속도 개선
# 조사 오류가 늘어나면 원래 규칙으로 되돌려 비교해 보세요 (CHANGELOG 참고)
KOREAN_PARTICLE_RULE = "\n한국어 조사(은/는, 이/가, 을/를)는 앞 글자 받침 유무에 맞춰 정확히 써."

EMOTION_DESC = {
    "happy": "기분 최고조(장난기 많고 신남)",
    "neutral": "평온하고 여유로움",
    "bored": "심심하고 나른함",
    "annoyed": "살짝 삐지고 퉁명스러움"
}


def _save_turn(user_text: str, reply: str):
    db_manager.save_chat_log("user", user_text, user_id=1)
    db_manager.save_chat_log("assistant", reply, user_id=1)


def generate_text_response(user_input: str, is_system_event: bool = False, allow_random: bool = True,
                           has_action: bool = False) -> tuple[str, dict]:
    clean_input = user_input.strip()
    has_time_query = False
    time_info = ""

    # 1. 동적 기분 및 상태 갱신 (DB 수치만 갱신)
    mood_state = mood_mgr.update_and_get_state("" if is_system_event else clean_input)

    reply_lang = tu.detect_reply_language(clean_input)
    is_foreign = reply_lang != "ko"

    # 2. 이스터에그 및 고정 페어 응답 처리
    if not is_system_event:
        if clean_input in EASTER_EGGS:
            reply = EASTER_EGGS[clean_input]
            _save_turn(clean_input, reply)
            return reply, mood_state

        is_date_query = bool(tu.DATE_QUERY.search(clean_input))
        is_clock_query = bool(tu.CLOCK_QUERY.search(clean_input))
        has_time_query = is_date_query or is_clock_query

        if has_time_query:
            date_text, clock_text = tu.format_date_time(datetime.now(timezone(timedelta(hours=9))))
            time_info = f"현재 날짜는 {date_text}이고, 현재 시각은 {clock_text}이야."

            # 시간만 물어봤다면 Python이 직접 답변. 동작이 섞인 요청은 아래 LLM 경로로
            if not has_action:
                reply_parts = []
                if is_date_query:
                    reply_parts.append(f"오늘은 {date_text}이야.")
                if is_clock_query:
                    reply_parts.append(f"현재 시각은 {clock_text}이야.")
                reply = " ".join(reply_parts)
                _save_turn(clean_input, reply)
                return reply, mood_state

        # 시간 질문은 고정 대사·랜덤 대사로 바뀌지 않게 건너뜀
        if not has_time_query:
            rule_reply = tu.find_best_reply(clean_input, pair_data)
            if rule_reply:
                _save_turn(clean_input, rule_reply)
                return rule_reply, mood_state

            if (allow_random and not is_foreign and "날씨" not in clean_input and "시간" not in clean_input
                    and bot_only_data and random.random() < 0.3):
                reply = random.choice(bot_only_data)
                _save_turn(clean_input, reply)
                return reply, mood_state

    # 3. 시스템 프롬프트 조립 (꼭 필요한 조건만 주입)
    system_prompt = db_manager.get_kasha_system_prompt(user_id=1)
    if has_time_query:
        system_prompt += (
            f"\n[현재 날짜 및 시각: {time_info}]"
            "\n사용자가 날짜나 시간을 물어보면 위 정보를 그대로 사용해. 시간을 임의로 만들어내지 마."
        )

    mood_tag = EMOTION_DESC.get(mood_state.get("emotion_tag", "neutral"), "평온함")
    cola_note = ", 콜라가 매우 마시고 싶음" if mood_state.get("cola_craving", 0) >= 70 else ""
    system_prompt += f"\n[상태: {mood_tag}{cola_note}]"

    # 날씨는 날씨 관련 표현이 있을 때만 조회 (판단은 db_manager.WEATHER_PATTERN 한 곳에서)
    weather_info = db_manager.get_weather_context(clean_input, city="Seoul")
    if weather_info:
        system_prompt += f"\n[날씨: {weather_info}]"

    # RAG 기억은 최대 150자로 제한해서 주입
    if not is_system_event:
        rag_context = db_manager.retrieve_rag_context(clean_input, user_id=1)
        if rag_context:
            system_prompt += f"\n[기억: {rag_context[:150]}]"

    system_prompt += f"\n{LANG_INSTRUCTIONS[reply_lang]}"
    if reply_lang == "ko":
        system_prompt += KOREAN_PARTICLE_RULE

    messages = [{"role": "system", "content": system_prompt}]

    # 최근 대화 기록은 4개(2턴)만 유지
    if not is_system_event and not is_foreign and not has_time_query:
        messages.extend(db_manager.get_recent_history(limit=4, user_id=1))

    messages.append({"role": "user", "content": clean_input})

    output = llm.create_chat_completion(
        messages=messages,
        max_tokens=60,
        temperature=0.45,
        top_p=0.8,
        repeat_penalty=1.18,
        stop=["<|im_end|>", "\n\n", "사용자:", "User:"]
    )

    raw_reply = output["choices"][0]["message"]["content"].strip()
    final_reply = tu.clean_response(tu.strip_stage_directions(raw_reply))

    # 정상 응답일 때만 DB 저장
    if not is_system_event and len(final_reply) >= 2:
        _save_turn(clean_input, final_reply)
        db_manager.extract_and_save_memory_async(llm, inference_lock, clean_input, user_id=1)

    return final_reply, mood_state


# ==========================================
# 캐릭터 동작 선택
# ==========================================
def choose_action(user_text: str, reply: str, emotion: str = "neutral") -> list:
    action = tu.requested_action(user_text)
    if action:
        return action

    if GESTURE_MODE != "llm":
        return tu.pick_gesture_by_rule(reply, emotion)

    # GESTURE_MODE=llm: 원래 방식 (LLM을 한 번 더 호출 → 더 다양하지만 느림)
    try:
        output = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": (
                    "Pick one body gesture for a character while she says her reply. "
                    "nod=agree, shake=deny, tilt=curious or confused, smile=happy, "
                    "wink=playful, look_left or look_right=thinking or distracted, "
                    "blink=surprised, none=nothing special."
                )},
                {"role": "user", "content": f"User: {user_text}\nReply: {reply}\nGesture:"}
            ],
            grammar=action_grammar,
            max_tokens=8,
            temperature=0.4
        )
        action = output["choices"][0]["message"]["content"].strip()
        return [action] if action in tu.ACTION_NAMES and action != "none" else []
    except Exception:
        log.exception("동작 선택 실패")
        return []


def say_step(text: str, mood_state: dict, action=None) -> dict:
    emotion = mood_state.get("emotion_tag", "neutral")
    v_param = EMOTION_VOICE_PARAMS.get(emotion, {"rate": TTS_RATE, "pitch": TTS_PITCH})
    return {
        "type": "say",
        "text": text,
        "audio_url": make_tts_sync(text, rate=v_param["rate"], pitch=v_param["pitch"]),
        "action": action or [],      # 말하면서 함께 하는 동작
    }


def build_reply(user_text: str) -> dict:
    parts = tu.split_sequence(user_text)
    log.info(f"[요청 분해] {parts}")
    steps = []

    if not any(kind == "action" for kind, _ in parts):
        # 동작 요청이 없는 보통 대화: 말하면서 동작
        reply, mood_state = generate_text_response(user_text)
        gesture = choose_action(user_text, reply, mood_state.get("emotion_tag", "neutral"))
        steps.append(say_step(reply, mood_state, gesture))

    elif all(kind == "action" for kind, _ in parts):
        # 동작만 요청: 동작을 마친 뒤 짧게 한마디
        mood_state = mood_mgr.update_and_get_state(user_text)
        for _, actions in parts:
            steps.append({"type": "action", "actions": actions})
        steps.append(say_step(random.choice(["이렇게?", "후후, 어때?", "좋았지?", "이 정도면 됐어?"]), mood_state))

    else:
        # 동작과 말이 섞인 요청: 말한 순서 그대로
        mood_state = {}
        for kind, value in parts:
            if kind == "action":
                steps.append({"type": "action", "actions": value})
            else:
                reply, mood_state = generate_text_response(tu.to_command(value), allow_random=False, has_action=True)
                steps.append(say_step(reply, mood_state))

    return {
        "response": " ".join(s["text"] for s in steps if s["type"] == "say"),
        "steps": steps,
        "emotion": mood_state.get("emotion_tag", "neutral"),
        "mood_score": mood_state.get("mood_score", 70),
    }


# ==========================================
# 5. mss 기반 화면 변화 감지
# ==========================================
def _open_screen_grabber():
    # mss 10.2+ 는 mss.MSS, 그 이전은 mss.mss() — 둘 다 지원
    return mss.MSS() if hasattr(mss, "MSS") else mss.mss()


def monitor_screen():
    """화면 캡처를 열지 못하면(절전, 원격 접속 등) 30초 뒤 다시 시도"""
    while True:
        try:
            _watch_screen()
        except Exception:
            log.exception("화면 감지를 시작하지 못했습니다. 30초 뒤 다시 시도합니다.")
        time.sleep(30)


def _watch_screen():
    global latest_screen_event
    prev_frame = None
    check_interval = 1.66
    last_error_log = 0.0

    with _open_screen_grabber() as sct:
        monitor = sct.monitors[1]
        while True:
            try:
                frame = np.array(sct.grab(monitor))
                gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
                small_frame = cv2.resize(gray, (0, 0), fx=0.25, fy=0.25)
                blurred = cv2.GaussianBlur(small_frame, (21, 21), 0)

                if prev_frame is not None and prev_frame.shape == blurred.shape:
                    if not is_busy() and (time.time() - last_interaction_time > SCREEN_COOLDOWN_SEC):
                        frame_delta = cv2.absdiff(prev_frame, blurred)
                        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
                        if np.sum(thresh > 0) > 2500:
                            with state_lock:
                                latest_screen_event = True

                prev_frame = blurred
            except Exception:
                # 같은 에러가 1.66초마다 쌓이지 않도록 1분에 한 번만 기록
                if time.time() - last_error_log > 60:
                    log.exception("화면 감지 중 오류")
                    last_error_log = time.time()
            time.sleep(check_interval)


# ==========================================
# 6. Flask 웹 라우트 API
# ==========================================
def _json_body() -> dict:
    data = request.get_json(silent=True)
    return data if isinstance(data, dict) else {}


def _shutdown_soon():
    """창을 먼저 닫고 프로세스 종료 (DB는 요청마다 열고 닫으므로 남은 연결 없음)"""
    def _run():
        time.sleep(1)
        for w in list(webview.windows):
            try:
                w.destroy()
            except Exception:
                log.exception("창 닫기 실패")
        time.sleep(0.5)
        os._exit(0)
    threading.Thread(target=_run, daemon=True).start()


SHUTDOWN_WORDS = {"종료", "whdfy"}   # whdfy = 한글 자판 상태로 친 '종료'


@app.route("/")
def index():
    # 위젯 화면은 templates/index.html 또는 static/index.html 어느 쪽에 있어도 동작
    if (TEMPLATES_DIR / "index.html").is_file():
        return render_template("index.html")
    if (STATIC_DIR / "index.html").is_file():
        return send_from_directory(STATIC_DIR, "index.html")
    log.error(f"index.html 을 찾을 수 없습니다: {TEMPLATES_DIR} 또는 {STATIC_DIR}")
    return "index.html 을 찾을 수 없습니다. templates/ 또는 static/ 폴더에 넣어 주세요.", 500


@app.route("/api/chat", methods=["POST"])
def chat_api():
    begin_busy()
    try:
        with inference_lock:
            user_text = str(_json_body().get("text", "")).strip()
            if not user_text:
                return jsonify({"error": "text가 비어 있습니다."}), 400
            if user_text in SHUTDOWN_WORDS:
                farewell_text = "즐거웠어!"
                audio_url = make_tts_sync(farewell_text)
                _shutdown_soon()
                return jsonify({"response": farewell_text, "audio_url": audio_url, "shutdown": True})

            return jsonify(build_reply(user_text))
    except Exception as e:
        log.exception("/api/chat 처리 실패")
        return jsonify({"error": str(e)}), 500
    finally:
        end_busy()


@app.route("/api/tts", methods=["POST"])
def tts_api():
    try:
        with inference_lock:
            text = str(_json_body().get("text", "")).strip()
            return jsonify({"audio_url": make_tts_sync(text)})
    except Exception as e:
        log.exception("/api/tts 처리 실패")
        return jsonify({"error": str(e)}), 500


SAMPLE_RATE = 16000
audio_chunks = []
audio_stream = None


def _audio_callback(indata, frames, time_info, status):
    if is_recording:
        audio_chunks.append(indata.copy())


@app.route("/api/record/start", methods=["POST"])
def record_start_api():
    global is_recording, audio_chunks, audio_stream, latest_screen_event
    with state_lock:                      # 확인과 변경을 한 번에
        if is_recording or busy_count > 0:
            return jsonify({"status": "busy"}), 400
        is_recording = True
        latest_screen_event = False

    try:
        audio_chunks = []
        audio_stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                                      callback=_audio_callback)
        audio_stream.start()
        return jsonify({"status": "recording"})
    except Exception as e:
        log.exception("녹음 시작 실패")
        with state_lock:
            is_recording = False
        return jsonify({"error": str(e)}), 500


@app.route("/api/record/stop", methods=["POST"])
def record_stop_api():
    global is_recording, audio_stream, busy_count
    with state_lock:
        if not is_recording:
            return jsonify({"status": "not_recording"}), 400
        is_recording = False
        busy_count += 1                   # 녹음 -> 처리 중으로 넘김

    try:
        if audio_stream is not None:
            audio_stream.stop()
            audio_stream.close()
            audio_stream = None

        if not audio_chunks:
            return jsonify({"user_text": "", "response": ""})

        audio_data = np.concatenate(audio_chunks, axis=0).flatten()
        if len(audio_data) < SAMPLE_RATE * 0.4:
            return jsonify({"user_text": "", "response": ""})

        with inference_lock:
            segments, _ = stt_model.transcribe(
                audio_data,
                beam_size=2,
                vad_filter=True,
                initial_prompt="안녕하세요. 한국어와 English, 中文, 日本語 대화를 자연스럽게 받아적습니다."
            )
            user_text = "".join(seg.text for seg in segments).strip()
            log.info(f"음성 인식 결과: {user_text}")

            if not user_text:
                return jsonify({"user_text": "", "response": ""})

            if user_text.replace(".", "") in SHUTDOWN_WORDS:
                farewell_text = "즐거웠어!"
                audio_url = make_tts_sync(farewell_text)
                _shutdown_soon()
                return jsonify({"user_text": user_text, "response": farewell_text,
                                "audio_url": audio_url, "shutdown": True})

            return jsonify({"user_text": user_text, **build_reply(user_text)})
    except Exception as e:
        log.exception("/api/record/stop 처리 실패")
        return jsonify({"error": str(e)}), 500
    finally:
        end_busy()


@app.route("/api/check_screen", methods=["GET"])
def check_screen_api():
    global latest_screen_event, last_spontaneous_time, last_screen_roll_time

    now = time.time()
    with state_lock:
        has_event = latest_screen_event
        latest_screen_event = False
        idle_sec = now - last_interaction_time

    if is_busy() or idle_sec <= SCREEN_COOLDOWN_SEC:
        return jsonify({"changed": False})

    # 1. 시간대/방치시간 기반 자발적 발화 (마지막 자발적 발화 후 일정 시간 경과 시)
    if (now - last_spontaneous_time >= SPONTANEOUS_INTERVAL_SEC) and (idle_sec >= 180.0):
        if inference_lock.acquire(blocking=False):
            try:
                mood_state = mood_mgr.update_and_get_state("")      # 상태만 읽기
                mood_score = mood_state.get("mood_score", 70)

                trigger_type, line = spontaneous_mgr.pick_spontaneous_line(idle_sec, mood_score)
                audio_url = spontaneous_mgr.get_or_create_cached_tts(line, make_tts_sync)

                mark_interaction()
                last_spontaneous_time = time.time()
                return jsonify({
                    "changed": True,
                    "response": line,
                    "action": choose_action("", line, mood_state.get("emotion_tag", "neutral")),
                    "audio_url": audio_url,
                    "trigger": trigger_type,
                    "emotion": mood_state.get("emotion_tag", "neutral"),
                    "mood_score": mood_score
                })
            except Exception:
                log.exception("자발적 발화 생성 실패")
            finally:
                inference_lock.release()

    # 2. 화면 변화 감지 반응 (반응할지는 대사·음성을 만들기 전에 결정)
    if has_event and now - last_screen_roll_time > SCREEN_COOLDOWN_SEC:
        last_screen_roll_time = now
        if random.random() >= SCREEN_REACTION_PROBABILITY:
            return jsonify({"changed": False})

        if not inference_lock.acquire(blocking=False):
            return jsonify({"changed": False})

        try:
            cached = db_manager.get_cached_audio("screen_change")
            if cached and (STATIC_DIR / cached["audio_path"].replace("/static/", "")).exists():
                mark_interaction()
                return jsonify({"changed": True, "response": cached["response_text"],
                                "audio_url": cached["audio_path"]})

            prompt = "화면 상황이 바뀌었어. 자신이 누구인지 밝히지 말고, 은근히 예리한 관찰력과 코카콜라 타령을 섞어 무심하게 한 마디만 해."
            reaction_text, mood_state = generate_text_response(prompt, is_system_event=True)
            audio_url = make_tts_sync(reaction_text)
            mark_interaction()
            return jsonify({
                "changed": True,
                "response": reaction_text,
                "action": choose_action("", reaction_text, mood_state.get("emotion_tag", "neutral")),
                "audio_url": audio_url,
                "emotion": mood_state.get("emotion_tag", "neutral"),
                "mood_score": mood_state.get("mood_score", 70)
            })
        except Exception:
            log.exception("화면 반응 생성 실패")
            return jsonify({"changed": False})
        finally:
            inference_lock.release()

    return jsonify({"changed": False})


# ------------------------------------------
# 마작 시뮬레이터 연동
#   http://127.0.0.1:5000/mahjong 에서 열면 같은 주소라 그대로 동작
#   mahjong.html 파일을 직접 연 경우(file://)를 위해 /api/mahjong 에만 CORS 허용
#   (/api/chat 은 '종료' 명령도 받으므로 다른 사이트에서 부를 수 없게 그대로 둠)
# ------------------------------------------
MAHJONG_ALLOWED_ORIGINS = {"null", f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"}


@app.after_request
def _mahjong_cors(response):
    origin = request.headers.get("Origin")
    if request.path.startswith("/api/mahjong") and origin in MAHJONG_ALLOWED_ORIGINS:
        response.headers["Access-Control-Allow-Origin"] = origin
        response.headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type"
        response.headers["Vary"] = "Origin"
        if request.headers.get("Access-Control-Request-Private-Network") == "true":
            response.headers["Access-Control-Allow-Private-Network"] = "true"
    return response


@app.route("/mahjong")
def mahjong_page():
    return send_from_directory(STATIC_DIR, "mahjong.html")


@app.route("/api/mahjong", methods=["POST", "OPTIONS"])
def mahjong_api():
    if request.method == "OPTIONS":
        return ("", 204)

    body = _json_body()
    prompt = str(body.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "prompt가 비어 있습니다."}), 400
    if len(prompt) > 2000:
        return jsonify({"error": "prompt가 너무 깁니다."}), 400

    parsed = mahjong.parse_simulator_prompt(prompt)
    tiles = parsed["hand"] + [parsed["drawn"]] if parsed else None

    # 화료 판정은 서버가 직접 (LLM에게 맡기면 화료형이 아닌데도 '쯔모'를 남발함)
    if tiles and mahjong.is_agari(tiles):
        log.info("[마작] 화료형 → 쯔모 (규칙 판정)")
        return jsonify({"answer": "쯔모", "raw": "쯔모", "constrained": True, "seconds": 0, "decided_by": "rule"})

    # 실력 단계: 서버가 샹텐·유효패를 직접 계산해, 카샤가 고를 수 있는 패를 좋은 후보로 제한
    #   강함 = 최선 수만, 보통 = 샹텐 후퇴 없이 유효패가 최선의 75% 이상인 후보 최대 3개
    skill = str(body.get("skill", MAHJONG_SKILL))
    if skill not in mahjong.SKILL_LEVELS:
        skill = "normal"
    choices, user_prompt = None, prompt
    if tiles:
        visible = tiles + mahjong.parse_discards_line(prompt)
        analysis = mahjong.analyze_discards(tiles, visible)
        choices = mahjong.allowed_discards(analysis, skill)
        if len(choices) == 1:       # 고를 게 하나뿐이면 모델을 부르지 않음 (빠름)
            log.info(f"[마작] 버림: {choices[0]} (실력={skill}, 후보 1개 → 바로 결정)")
            return jsonify({"answer": f"버림: {choices[0]}", "raw": choices[0], "constrained": True,
                            "seconds": 0, "decided_by": "rule", "skill": skill, "choices": choices})
        info = {r["discard"]: r for r in analysis}
        user_prompt += "\n\n[이번에 고를 수 있는 후보 — 모두 좋은 수야, 이 중에서 골라]\n" + "\n".join(
            f"- {t}: {info[t]['shanten']}샹텐, 유효패 {info[t]['ukeire']}장" for t in choices)

    # 손패를 읽었으면 '쯔모'를 문법에서 빼서 아예 말할 수 없게 함
    grammar = LlamaGrammar.from_string(
        mahjong.build_discard_grammar(choices or tiles, allow_tsumo=tiles is None), verbose=False)

    begin_busy()
    try:
        with inference_lock:
            t0 = time.time()
            output = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": mahjong.MAHJONG_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                grammar=grammar,
                max_tokens=12,
                temperature=MAHJONG_TEMPERATURE,
            )
            elapsed = time.time() - t0
        raw = output["choices"][0]["message"]["content"].strip()
        action = mahjong.parse_model_answer(raw)
        log.info(f"[마작] {raw} ({elapsed:.1f}초, 손패 제한={'켜짐' if parsed else '꺼짐'}, "
                 f"후보={','.join(choices) if choices else '전체'}, 실력={skill or '-'})")
        return jsonify({
            "answer": mahjong.to_simulator_answer(action),
            "raw": raw,
            "constrained": bool(parsed),
            "seconds": round(elapsed, 2),
            "decided_by": "llm",
            "skill": skill,
            "choices": choices,
        })
    except Exception as e:
        log.exception("/api/mahjong 처리 실패")
        return jsonify({"error": str(e)}), 500
    finally:
        end_busy()


# ------------------------------------------
# 대국 반응: 시뮬레이터 → /api/mahjong/event → 큐 → 위젯이 /api/events 로 가져가 말함
#   (/api/check_screen 은 18초·10초 쿨다운이 있어 대국 중에는 거의 말하지 못하므로 별도 경로)
# ------------------------------------------
reaction_queue = mahjong.ReactionQueue(max_age=8.0)


@app.route("/api/mahjong/event", methods=["POST", "OPTIONS"])
def mahjong_event_api():
    if request.method == "OPTIONS":
        return ("", 204)

    body = _json_body()
    event = str(body.get("event", "")).strip()
    reaction = mahjong.pick_reaction(event, tile=str(body.get("tile", "")).strip() or None)
    if not reaction:
        return jsonify({"error": f"알 수 없는 이벤트: {event}"}), 400

    mark_interaction()            # 시뮬레이터 화면이 바뀌어도 '화면 변화 혼잣말'이 끼어들지 않게
    mood_text = mahjong.REACTION_MOOD_TEXT.get(event)
    if mood_text:
        mood_mgr.update_and_get_state(mood_text)

    try:
        reaction["audio_url"] = spontaneous_mgr.get_or_create_cached_tts(reaction["text"], make_tts_sync)
    except Exception:
        log.exception("반응 음성 준비 실패")
        reaction["audio_url"] = ""   # 음성 없이 말풍선만

    reaction_queue.push(reaction, time.time())
    log.info(f"[마작 반응] {event}: {reaction['text']}")
    return jsonify({"queued": True, "text": reaction["text"]})


@app.route("/api/events", methods=["GET"])
def events_api():
    item = reaction_queue.pop(time.time())
    return jsonify({"event": item} if item else {})


def prewarm_reaction_voices():
    """반응 대사 음성을 미리 만들어 둠 → 대국 중 지연 없이 재생, 이후에는 인터넷 없이도 재생"""
    made = 0
    for line in mahjong.all_reaction_lines():
        try:
            if spontaneous_mgr.get_or_create_cached_tts(line, make_tts_sync):
                made += 1
        except Exception:
            log.exception("반응 음성 미리 만들기 실패")
            break
    log.info(f"마작 반응 음성 준비 완료: {made}/{len(mahjong.all_reaction_lines())}개")


# ==========================================
# 7. 실행
# ==========================================
# ------------------------------------------
# 창 관리: 위젯(카샤) + 마작 연습장
# ------------------------------------------
main_window = None       # 카샤 위젯
mahjong_window = None    # 마작 연습장 (닫혀 있으면 None)
MAHJONG_URL = f"http://127.0.0.1:{PORT}/mahjong"


def _forget_mahjong_window():
    global mahjong_window
    mahjong_window = None


def open_mahjong_window():
    """마작 연습장 창 열기. 이미 열려 있으면 앞으로 가져옴"""
    global mahjong_window
    if OPEN_MAHJONG == "browser":
        import webbrowser
        webbrowser.open(MAHJONG_URL)
        return
    if mahjong_window is not None:
        try:
            mahjong_window.restore()   # 최소화돼 있으면 되살림
            mahjong_window.show()
            return
        except Exception:
            mahjong_window = None      # 이미 닫힌 창이면 새로 만듦
    mahjong_window = webview.create_window(
        title="카샤 마작 연습장",
        url=MAHJONG_URL,
        width=1400,
        height=900,
        min_size=(900, 600),
    )
    mahjong_window.events.closed += _forget_mahjong_window


def _quit_app():
    """위젯을 닫으면 앱 전체 종료 (마작 창만 남아 서버가 계속 도는 일 방지)"""
    log.info("위젯이 닫혀 앱을 종료합니다.")
    logging.shutdown()
    os._exit(0)


class Api:
    """위젯 화면(JS)에서 window.pywebview.api.* 로 부르는 함수"""

    def resize_window(self, width, height):
        if main_window is not None:
            main_window.resize(int(width), int(height))

    def open_mahjong(self):
        open_mahjong_window()


def init_runtime():
    """DB·모델·백그라운드 스레드 준비. (import 만으로는 아무것도 로드하지 않음)"""
    global llm, stt_model, action_grammar, mood_mgr, spontaneous_mgr, pair_data, bot_only_data

    db_manager.init_db()
    missing = db_manager.missing_tables()
    if missing:
        log.warning(
            f"kasha.db에 테이블이 없습니다: {', '.join(missing)} → 해당 기능(기억·RAG·대화 기록 등) 없이 실행합니다.\n"
            "  예전에 쓰던 폴더의 kasha.db 를 이 폴더로 복사하거나, kasha.sql 에 해당 테이블을 추가하세요.")
    mood_mgr = MoodManager(str(DB_FILE))
    spontaneous_mgr = SpontaneousTalkManager(db_path=DB_FILE, static_dir=STATIC_DIR)
    pair_data, bot_only_data = tu.load_pairs(DATA_FILE)
    log.info(f"고정 대사 {len(pair_data)}쌍, 랜덤 대사 {len(bot_only_data)}개 로드")

    devices = detect_devices(DEVICE_PREFERENCE)
    cpu_threads = max(2, (os.cpu_count() or 4) // 2)

    log.info(f"llama.cpp 기반 GGUF 모델 로딩 중... ({GGUF_MODEL_PATH.name})")
    if not GGUF_MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"GGUF 모델 파일을 찾을 수 없습니다: {GGUF_MODEL_PATH}\n"
            "README의 '모델 준비'를 참고하거나 KASHA_MODEL_PATH 환경 변수로 경로를 지정하세요.")

    llm = Llama(
        model_path=str(GGUF_MODEL_PATH),
        chat_format="chatml",
        n_ctx=2048,
        n_gpu_layers=devices["n_gpu_layers"],
        n_threads=cpu_threads,
        n_batch=512,
        verbose=False
    )
    action_grammar = LlamaGrammar.from_string(
        "root ::= " + " | ".join(f'"{a}"' for a in tu.ACTION_NAMES), verbose=False)
    log.info(f"{devices['llm_label']} 모델 로드 완료")

    log.info("STT 모델 로딩 중...")
    stt_kwargs = {"device": devices["whisper_device"], "compute_type": devices["whisper_compute"]}
    if devices["whisper_device"] == "cpu":
        stt_kwargs["cpu_threads"] = cpu_threads
    stt_model = WhisperModel("small", **stt_kwargs)
    log.info(f"{devices['whisper_device'].upper()} STT 모델 로드 완료")

    threading.Thread(target=monitor_screen, name="screen-monitor", daemon=True).start()
    if PREWARM_REACTIONS:
        threading.Thread(target=prewarm_reaction_voices, name="prewarm-voices", daemon=True).start()


def start_flask():
    flask.cli.show_server_banner = lambda *args, **kwargs: None
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    app.run(host="127.0.0.1", port=PORT, debug=False, use_reloader=False)


# [지연 시간 측정] 필요할 때만 아래 두 줄 맨 앞의 "# "를 지우세요 (latency.py 필요)
# import latency
# latency.install(globals())

if __name__ == "__main__":
    init_runtime()
    log.info("백엔드&DB 시스템 가동 중")
    threading.Thread(target=start_flask, name="flask", daemon=True).start()
    time.sleep(1.5)

    main_window = webview.create_window(
        title="AI Mascot Widget",
        url=f"http://127.0.0.1:{PORT}",
        width=500,
        height=320,
        min_size=(380, 220),
        frameless=True,
        easy_drag=True,
        resizable=True,
        on_top=True,
        transparent=True,
        js_api=Api()
    )
    main_window.events.closed += _quit_app

    if OPEN_MAHJONG in ("window", "browser"):
        open_mahjong_window()

    webview.start()
