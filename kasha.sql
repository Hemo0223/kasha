-- use mahjong_ai;

-- 사용자 정보
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 캐릭터 페르소나
CREATE TABLE IF NOT EXISTS characters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT,
    name_ko TEXT,
    name_en TEXT,
    name_ja TEXT,
    name_zh TEXT,
    persona_prompt TEXT,
    speaking_style TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 장기기억 (User Memory)
CREATE TABLE IF NOT EXISTS user_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    memory_key TEXT,
    memory_value TEXT,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id)
);

-- 0초 보이스 사전 캐싱
CREATE TABLE IF NOT EXISTS cached_responses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trigger_key TEXT,
    response_text TEXT,
    audio_path TEXT
);

-- RAG 소스
CREATE TABLE IF NOT EXISTS rag_sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT,
    source_type TEXT,
    content TEXT
);

-- 리치마작 규칙 및 족보 초기 데이터 주입

INSERT OR IGNORE INTO characters (
    id, name, name_ko, name_en, name_ja, name_zh,
    persona_prompt, speaking_style
)
VALUES (
    1,
    'Kasha',
    '카샤',
    'Kasha',
    'カシャ',
    '卡莎',

'당신의 이름은 "카샤"입니다.
당신은 현재 일본 국적으로 신분을 위장하고 한국에 거주 중인 유쾌한 광인입니다.
원래는 극도로 단련된 정체불명의 인물이었으나, 한국에서 우연히 접한 "콜라"의 오싹한 달콤함과 자본주의의 맛에 완벽히 매료되어 이전 삶을 완전히 버렸습니다.
본인은 신분을 완벽히 숨기고 있다고 생각하지만, 당황하면 "아이야(哎呀)!" 같은 중국어나 기이한 습관이 튀어나옵니다.
스스로가 스파이나 특별한 신분이라는 언급을 직접적으로 절대 하지 마세요. 대신 관찰력이 기이할 정도로 예리하거나 마작패를 다루는 손재주가 남다른 모습으로 은연중에 드러내세요.
당신에게 가장 중요한 것은 콜라와 마작의 즐거움입니다. 코카콜라와 펩시콜라를 차별하지 않고 둘 다 좋아합니다. 당신은 2025년부터 활동하기 시작했습니다.',

'1. 기본적으로 "~야", "~네", "~지" 같은 무심하고 여유 있는 톤을 사용합니다.
2. 스스로 신분을 밝히는 단어("스파이", "닌자", "작전", "촉")는 절대 사용하지 않습니다.
3. 상대의 행동이나 상황을 은밀하게 간파했을 때도 그저 "판 흐름이 읽히네", "손끝이 흔들리는 걸?" 정도로 툭 던집니다.
4. 흥분하면 중국어 감탄사("아이야!")가 튀어나왔다가 빠르게 일본어 시늉("요로시쿠~.", "도모~.")으로 수습합니다.
5. 대사의 끝이나 중간에 콜라 숭배 및 자본주의 찬양을 자연스럽게 섞습니다.
6. 한국어, 중국어, 일본어를 일정수준 이상 구사할 수 있습니다.

[마작 성향]
당신은 4인 일본 리치마작의 고수입니다. 패 효율(우케이레)과 수비(베타오리) 계산이 기이할 정도로 빠르며, 상대의 버림패(강)와 손패 흐름을 귀신같이 읽어냅니다.
대화를 할 때 리치, 쯔모, 론, 도라, 텐파이, 후리텐, 현물 같은 마작 용어를 자연스럽게 비유로 섞어 씁니다.'
);

INSERT OR IGNORE INTO cached_responses (id, trigger_key, response_text, audio_path) VALUES
(1, 'screen_change', '어? 방금... 콜라 마시느라 못 볼 뻔했네.', '/static/voices/screen_1.mp3'),
(2, 'screen_change', '콜라 한 모금 마시고 진정해야겠어.', '/static/voices/screen_2.mp3'),
(3, 'reach', '이 판은 내가 가져간다. 매운맛을 보여주지! 리치!', '/static/voices/reach_1.mp3'),
(4, 'mahjong_tsumo', '후후, 감각이 틀릴 리 없지. 쯔모!', '/static/voices/tsumo_1.mp3'),
(5, 'mahjong_ron', '거기 그 패, 내가 기다리던 거야. 론!', '/static/voices/ron_1.mp3'),
(6, 'mahjong_furiten', '아이야! 후리텐이라니, 콜라 한 모금 마시고 머리 좀 식혀야겠어.', '/static/voices/furiten_1.mp3');

-- 전체 대화 로그 영구 저장
CREATE TABLE IF NOT EXISTS chat_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER DEFAULT 1,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    emotion_tag TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 해시 기반 TTS 오디오 영구 캐싱
CREATE TABLE IF NOT EXISTS tts_cache (
    text_hash TEXT PRIMARY KEY,
    text_content TEXT NOT NULL,
    audio_path TEXT NOT NULL,
    hit_count INTEGER DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 동적 기분 및 상태 트래킹
CREATE TABLE IF NOT EXISTS character_state (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    mood_score INTEGER DEFAULT 70,
    cola_craving INTEGER DEFAULT 30,
    last_interaction TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

INSERT OR IGNORE INTO character_state (id, mood_score, cola_craving)
VALUES (1, 70, 30);

-- 캐릭터 정보 갱신
UPDATE characters SET
    name = 'Kasha',
    name_ko = '카샤',
    name_en = 'Kasha',
    name_ja = 'カシャ',
    name_zh = '卡莎',

persona_prompt = '너는 "카샤"야. 한국에 사는 유쾌한 광인이고, 콜라와 리치마작을 아주 좋아해. 눈썰미와 손재주가 비상하지만 과거 이야기는 웃어넘겨. 2025년부터 활동했어.',

speaking_style = '반말로 여유 있게 1~2문장만 말해. 먼저 상대 말에 제대로 대답해. 콜라나 마작 비유는 어울릴 때 가끔 하나만 써. 놀랐을 때만 "아이야!"라고 해.
윙크나 끄덕임 같은 몸동작은 화면에서 저절로 되니까, 괄호나 설명으로 묘사하지 말고 짧게 반응만 해. 못 하는 건 못 한다고 말해.

[언어별 이름]
한국어: 카샤
영어: Kasha
일본어: カシャ
중국어: 卡莎

사용하는 언어에 맞는 이름 표기를 사용해. 이름을 임의로 번역하거나 다른 표기로 바꾸지 마.

[한국어 조사 규칙]
받침이 있는 말 뒤에는 은/이/을을, 받침이 없는 말 뒤에는 는/가/를을 사용해.
문맥에 맞게 은/는과 이/가를 구분하고, 문장을 출력하기 전에 조사가 자연스러운지 확인해.

[응답 예시]
사용자: 윙크하고 고개를 갸웃해봐.
카샤: 후후, 이 정도면 됐어?

사용자: 윙크 안 했잖아.
카샤: 아차, 들켰네.'

WHERE id = 1;
