# 🀄 카샤 (Kasha) - 로컬 LLM 데스크톱 마스코트

> **개발 중 (WIP)** — 기능이 계속 추가되고 있습니다.

리치마작과 콜라를 좋아하며 유쾌한 AI입니다. 인터넷 없이 내 PC에서 대화하고, 말하면서 입을 움직이고, 화면을 보고 혼잣말을 합니다. 지금은 마작을 직접 두는 AI 플레이어로 키우는 중입니다.

## 실행 환경
- OS: Windows 11 (MacOS, Linux에서는 테스트 해본 적 없음.)
- Python: 3.10.11
- LLM: Qwen2.5-7B-Instruct-abliterated.Q4_K_M (gguf 파일)

## 주요 기능

| 기능 | 설명 |
|---|---|
| 대화 | Qwen2.5 7B(GGUF, llama.cpp)로 1~2문장 짧은 답변. 한/중/일/영 입력 언어에 맞춰 답함 |
| 음성 | edge-tts로 한/중/일/영이 섞인 문장을 언어별 성우로 나눠 합성 |
| 립싱크 | 단어별 발음 시각과 한글 자모·가나를 분석해 입 모양(아/이/오/다묾) 시간표 생성 |
| 음성 인식 | faster-whisper (small) |
| 동작 | "윙크하고 시간 알려준 다음에 끄덕여" 같은 요청을 순서대로 분해해 실행 |
| 기분 / 상태 | 대화 내용, 방치 시간, 시간대에 따라 기분과 '콜라 갈증'이 변하고 말투/목소리가 달라짐 |
| 기억 | 자기소개 문장(이름, 취미, 좋아하는 것 등)을 규칙 기반으로 저장, 마작 용어 RAG 검색 |
| 혼잣말 | 화면 변화 감지, 시간대/방치 시간에 맞춘 자발적 발화 (음성 캐시로 즉시 재생) |
| **마작** | 일인 마작 시뮬레이터와 연결해 카샤가 직접 패를 버림 (아래 참고) |

## 마작 시뮬레이터

카샤를 켠 뒤 브라우저에서 **http://127.0.0.1:5000/mahjong** 을 엽니다.

- **카샤에게 묻기 / 카샤 자동 대국**: 시뮬레이터가 손패를 텍스트로 보내면 카샤가 버릴 패를 답합니다.
- 카샤 쪽은 질문에서 손패를 읽어 **가진 패만 고를 수 있는 문법(GBNF)** 으로 LLM 출력을 제한하므로, 없는 패를 버리는 무효 수가 나오지 않습니다.
- 같은 **시드**로 다시 두면 같은 판이 나와서, 버전별 실력을 비교할 수 있습니다.
- 유효패 기준 봇의 기준선(18순 화료율 약 21%)과 카샤의 판단 일치율을 함께 기록합니다.
- `static/mahjong.html` 파일만 따로 열어도 됩니다(복사·붙여넣기 모드 또는 `http://127.0.0.1:5000/api/mahjong` 직접 연결).

현재는 1단계(혼자 패 만들기)입니다. 울기/리치/역 판정/점수 계산은 이후 단계에서 추가합니다.

## 구조

```
kasha_app.py          앱 본체 (Flask API + pywebview 창, 모델 로딩)
text_utils.py         텍스트 처리: 언어 분리, 출력 정리, 동작 요청 해석, 규칙 기반 동작 선택
mahjong.py            시뮬레이터 질문 해석, 마작용 문법 생성
character_state.py    기분 / 콜라 갈증
spontaneous_talk.py   혼잣말 대사 풀, 음성 캐시
visemes.py            입 모양 시간표
db_manager.py         SQLite: 대화 기록, 장기 기억, RAG, 날씨
static/mahjong.html   마작 시뮬레이터
templates/index.html  위젯 화면
tests/                pytest + 시뮬레이터 테스트
```

## 설치

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**llama-cpp-python GPU 사용**: 기본 설치는 CPU 전용입니다. NVIDIA GPU는 CUDA 빌드, Intel GPU는 SYCL/Vulkan 빌드를 설치해야 합니다. 설치 방법은 [llama-cpp-python 문서](https://github.com/abetlen/llama-cpp-python)를 참고하세요.

### 모델 준비

Qwen2.5-7B-Instruct 의 GGUF(Q4_K_M 권장) 파일을 받아 프로젝트 폴더에 두거나, 경로를 환경 변수로 지정합니다.
ChatML 형식을 쓰는 다른 GGUF 모델도 동작합니다. 모델 파일은 저장소에 포함하지 않습니다(각 모델의 라이선스를 확인하세요).

### 데이터 파일

| 파일 | 저장소 포함 | 설명 |
|---|---|---|
| `kasha.sql` | O | 테이블 정의와 캐릭터 설정. 매 실행마다 실행되므로 `CREATE TABLE IF NOT EXISTS`, `INSERT OR IGNORE` 형태여야 함 |
| `chat.example.jsonl` | O | 고정 대사 예시. `chat.jsonl`로 복사해서 사용 |
| `chat.jsonl`, `kasha.db`, `kasha.log` | X | 개인 대화/기억/로그 (`.gitignore`) |

## 실행

```bash
python kasha_app.py
```

| 환경 변수 | 기본값 | 설명 |
|---|---|---|
| `KASHA_MODEL_PATH` | `Qwen2.5-7B-Instruct-abliterated.Q4_K_M.gguf` | GGUF 모델 경로 |
| `KASHA_DEVICE` | `auto` | `auto` / `cpu` / `gpu` |
| `KASHA_GESTURE` | `rule` | `rule`(빠름) / `llm`(LLM이 동작 선택, 느림) |
| `KASHA_PORT` | `5000` | 내부 서버 포트 |

에러가 나면 실행 파일 옆의 `kasha.log`를 확인하세요.

## 테스트

모델이나 GPU 없이 실행됩니다. push할 때마다 GitHub Actions가 자동으로 실행합니다.

```bash
pip install -r requirements-dev.txt
python -m pytest -v                              # 파이썬 로직
node tests/test-logic.mjs static/mahjong.html     # 마작 시뮬레이터 로직
```

## 캐릭터 이미지

스케치는 개발자가 직접 그렸고, Gemini로 보정/생성했습니다.

## 만든 사람

2인 개인 프로젝트 (개발 / 자료 학습)

저는 개발 담당이고 자료 학습 담당도 깃허브 업로드에 동의했습니다.

## 라이선스

정해지는 대로 추가합니다.
