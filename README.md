# Stayneo2 - New Blanc Hotel AI 음성 컨시어지

New Blanc Central Myeongdong 호텔 전용 AI 음성/텍스트 챗봇입니다. 음성 또는 타이핑으로
질문하면 호텔 FAQ와 실제 고객 예약 데이터를 바탕으로 답하고, 립싱크 아바타 영상과
음성으로 응답합니다. 한국어/영어/일본어/중국어 4개 언어를 지원합니다.

## 목차

1. [준비물 (시작 전에)](#준비물-시작-전에)
2. [프로젝트 구조](#프로젝트-구조)
3. [주요 기능](#주요-기능)
4. [시스템 요구사항](#시스템-요구사항)
5. [설치](#설치)
6. [QA 데이터를 한국어 외 3개 언어로 변환하기](#qa-데이터를-한국어-외-3개-언어로-변환하기)
7. [실행](#실행)
8. [외부에 공개하기 (선택, Cloudflare Tunnel)](#외부에-공개하기-선택-cloudflare-tunnel)
9. [전체 명령어 요약 (Cheat Sheet)](#전체-명령어-요약-cheat-sheet)
10. [파이프라인](#파이프라인)
11. [예약 조회(체크인 정보) 기능](#예약-조회체크인-정보-기능)
12. [성능 평가](#성능-평가) (타이핑 테스트 / 음성 테스트, 결과는 각각 엑셀 파일로 저장)
13. [테스트](#테스트)
14. [참고](#참고)

---

## 준비물 (시작 전에)

실행에 앞서 아래 3가지를 준비해야 합니다.

### 1. OpenAI(GPT) API 키

LLM 응답(GPT-4o-mini), STT/TTS, RAG 임베딩, QA 다국어 번역까지 전 구간에서 사용합니다.
[OpenAI API Keys](https://platform.openai.com/api-keys)에서 발급받아 아래 "환경 변수 설정"
단계에서 `voice-chatbot/.env`에 넣습니다. (과금이 발생하는 키이므로 절대 커밋/공유하지
마세요 - `.env`는 `.gitignore`에 이미 제외되어 있습니다.)

사람이 직접 준비하거나 교체해야 하는 데이터(QA·체크인 정보)는 전부 **`voice-chatbot/input/`**
폴더 하나에 모여 있습니다. 새 데이터를 올리거나 바꿀 때도 이 폴더 안에 넣으면 됩니다.

### 2. QA 데이터셋 (호텔 FAQ)

- `voice-chatbot/input/rag.txt` - 뉴 블랑 명동 센트럴 호텔 FAQ 원본(한국어). `**Q:**`(질문)
  /`**A:**`(정답)/`**F:**`(후속 질문) 형식을 가진 JSON 배열입니다.
- 저장소에는 57문항짜리 샘플이 이미 포함되어 있어 그대로 사용해도 되고, 자신의 호텔
  FAQ로 교체해도 됩니다(같은 포맷을 유지해야 `rag/rag.py`가 파싱할 수 있습니다).
- 이 데이터를 바꾸면 반드시 [QA 데이터를 한국어 외 3개 언어로 변환하기](#qa-데이터를-한국어-외-3개-언어로-변환하기)를
  다시 실행해서 영/일/중 번역본(`input/rag_en.txt` 등)을 갱신하세요.

### 3. 체크인 정보(예약) 데이터셋

- `voice-chatbot/input/reservations.json` - 고객 예약/체크인 정보(체크인·체크아웃 날짜,
  숙박일수, 객실 타입 등). 필드 구조는 `voice-chatbot/input/스테이네오_체크인API_명세_20251014.xlsx`
  (체크인 API 명세)를 따릅니다.
- 저장소에는 `generate_reservations.py`로 만든 가상 고객 12명의 샘플 데이터가 포함되어
  있어(테스트/데모용) 별도 준비 없이 바로 동작합니다.
- 실제 체크인 API와 연동하려면 이 파일을 실제 응답 형식으로 교체하거나,
  `generate_reservations.py`의 고객 명단/날짜를 수정해 재실행하세요.

---

## 프로젝트 구조

```
├── MuseTalk/                    # 립싱크 추론 프레임워크
│   ├── musetalk/                # 핵심 패키지 (UNet, VAE, 유틸리티)
│   └── models/                  # 사전학습 가중치 (다운로드 필요)
│
└── voice-chatbot/                     # 음성 챗봇 웹 애플리케이션
    ├── main.py                        # FastAPI WebSocket 서버
    ├── stt.py                         # faster-whisper 음성 인식 (STT)
    ├── llm.py                         # GPT 스트리밍 응답 (언어별 시스템 프롬프트)
    ├── tts.py                         # OpenAI TTS 음성 합성
    ├── musetalk_engine.py             # 아바타 준비 + 스톡 토킹 클립 생성/재생
    ├── reservations.py                # 예약 조회 (이름 인식 → 실제 데이터 응답)
    ├── generate_reservations.py       # 가상 고객 예약(체크인 정보) 데이터 생성 스크립트 (input/에 저장)
    ├── static/
    │   ├── language.html              # 첫 화면: 언어 선택
    │   └── index.html                 # 채팅 UI (음성 + 타이핑, 다국어 i18n)
    ├── tests/                         # 프로토콜 단위 테스트 (GPU/API 불필요)
    ├── input/                         # 사람이 준비/교체하는 데이터 (새 데이터는 항상 여기에 업로드)
    │   ├── rag.txt / rag_en.txt / rag_ja.txt / rag_zh.txt   # 언어별 호텔 FAQ(QA) 데이터
    │   ├── reservations.json              # 가상 고객 예약(체크인 정보) 데이터 (12명)
    │   └── 스테이네오_체크인API_명세_20251014.xlsx   # 체크인 정보 데이터 필드 명세
    ├── rag/                           # RAG 코드 (데이터는 input/, 코드만 여기)
    │   ├── rag.py                         # 임베딩 기반 RAG 검색 엔진
    │   └── translate_rag.py               # QA(FAQ) 데이터를 영/일/중 3개 언어로 번역하는 스크립트
    └── eval/                          # 성능 평가 스크립트 + 결과물 (모두 여기 안에서 생성됨)
        ├── evaluate.py                    # 타이핑 테스트: 번역/RAG 성능 자동 평가
        ├── evaluate_reservations.py       # 예약 조회 성능 자동 평가
        ├── evaluate_voice.py              # 음성 테스트: 파이프라인 종합 평가 (STT→RAG→LLM→TTS→립싱크)
        ├── evaluate_voice_external.py     # 외부 TTS 음성으로 만든 질문으로 강건성 평가
        ├── generate_eval_audio.py         # 음성 평가용 질문 오디오(eval_audio/) 생성 스크립트
        ├── xlsx_export.py                 # 평가 결과를 엑셀(.xlsx)로 저장하는 공용 헬퍼
        ├── tts_neural.zip                 # 외부 TTS 음성 평가용 샘플 fixture
        ├── eval_audio/ , eval_audio_neural/            # (생성됨) 평가용 합성/외부 음성
        └── eval_results_*.json/.xlsx, eval_voice_results_*.json/.xlsx,
            eval_reservations_results.json                # (생성됨) 평가 결과
```

경로는 전부 저장소 루트 기준 상대 경로입니다 (`voice-chatbot/입력파일` 형태) - 환경마다
절대 경로가 다르므로 실행 명령어도 항상 `cd`로 이동한 뒤 상대 경로로 스크립트를 부릅니다.

---

## 주요 기능

- **다국어 지원**: 접속 시 한/영/일/중 중 언어를 선택하면, 이후 UI·STT·RAG 검색·LLM
  응답이 전부 그 언어로 동작
- **음성 대화 + 타이핑 질문**: 마이크 대화 외에, STT/TTS/영상 생성을 건너뛰고 텍스트로만
  빠르게 답하는 타이핑 질문 기능 제공
- **스톡 토킹 클립 립싱크**: 응답마다 실시간 GPU 립싱크 추론을 돌리는 대신, 미리 만들어둔
  '말하는' 클립을 오디오 길이에 맞춰 재사용 (지연을 초 단위에서 수십 ms로 단축)
- **임베딩 기반 RAG**: 문자열 유사도가 아닌 의미 기반 검색으로 호텔 FAQ에 답변
- **예약 조회(체크인 정보)**: 발화에 등록된 고객 이름이 나오면 실제 예약 데이터(체크인/
  체크아웃/숙박일수/객실 등)로 답변, 이름을 반복하지 않는 후속 질문도 이어서 처리
- **자동 성능 평가**: 정답률·검색 정확도·응답 지연시간(평균/percentile)·예약 조회
  정확도·음성 파이프라인 종단 지연 등을 자동으로 측정하는 스크립트 포함

---

## 시스템 요구사항

- Python 3.10
- CUDA 지원 GPU (RTX 3080 12GB 이상 권장)
- FFmpeg
- OpenAI API 키 ([준비물](#준비물-시작-전에) 참고)

---

## 설치

### 1. Conda 환경 생성

Anaconda 기본 채널은 최신 conda에서 이용약관(ToS) 동의를 요구할 수 있습니다.
동의 절차 없이 진행하려면 conda-forge 채널을 씁니다.

```bash
conda create -n musetalk -c conda-forge --override-channels python=3.10
conda activate musetalk
```

### 2. PyTorch 설치 (MuseTalk 호환 버전 고정)

```bash
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118
```

### 3. MuseTalk 의존성 설치

```bash
pip install -r MuseTalk/requirements.txt
pip install -U openmim
mim install mmengine mmcv==2.0.1 mmdet==3.1.0 mmpose==1.1.0

# setuptools 81 이상이면 pkg_resources가 빠져 mmpose 로딩이 실패한다.
pip install "setuptools<81"
```

### 4. 모델 가중치 다운로드

```bash
sh MuseTalk/download_weights.sh
```

### 5. 챗봇 의존성 설치

```bash
pip install -r voice-chatbot/requirements.txt
```

> `TTS`(Coqui) 패키지는 코드에서 쓰지 않으니 추가로 설치하지 마세요 - 설치하면
> pip가 의존성 해결 과정에서 torch를 최신 버전으로 끌어올려 위 2번에서 고정한
> cu118 버전과 충돌합니다.

### 6. faster-whisper GPU 실행에 필요한 CUDA 12 라이브러리

STT(faster-whisper)의 GPU 백엔드는 CUDA 12용 cuBLAS/cuDNN이 필요합니다
(torch는 cu118을 쓰지만 이건 별개로 필요).

```bash
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

실행 시 아래 경로를 `LD_LIBRARY_PATH`에 넣어야 합니다 (실행 명령 참고).

### 7. 환경 변수 설정 (GPT API 키)

```bash
cp voice-chatbot/.env.example voice-chatbot/.env
# .env 파일을 열어 OPENAI_API_KEY에 준비물 1번에서 발급받은 키를 입력하세요
```

### 8. QA 데이터 준비 (최초 1회)

호텔 FAQ(`input/rag.txt`)를 한국어 외 3개 언어로 번역하고, 예약(체크인 정보) 샘플 데이터를
생성합니다. 자세한 설명은 바로 아래 [QA 데이터를 한국어 외 3개 언어로 변환하기](#qa-데이터를-한국어-외-3개-언어로-변환하기)를 참고하세요.

```bash
cd voice-chatbot
python rag/translate_rag.py      # input/rag.txt를 input/rag_en.txt / rag_ja.txt / rag_zh.txt로 번역
python generate_reservations.py  # 가상 고객 예약(체크인 정보) 데이터(input/reservations.json) 생성
```

---

## QA 데이터를 한국어 외 3개 언어로 변환하기

QA(호텔 FAQ) 데이터는 전부 **`voice-chatbot/input/`** 폴더 안에 있습니다. 새 QA를 올리거나
교체할 때도 이 폴더에 넣으면 됩니다(번역 스크립트는 `voice-chatbot/rag/`에 코드로 따로
있습니다). 호텔 FAQ는 `voice-chatbot/input/rag.txt`에 **한국어로만** 작성/관리하면 되고,
영어·일본어·중국어 3개 언어 버전은 `rag/translate_rag.py`가 GPT로 자동 번역해 만들어줍니다.

```bash
cd voice-chatbot
python rag/translate_rag.py
```

- 입력: `input/rag.txt` (한국어)
- 출력: `input/rag_en.txt`(영어) / `input/rag_ja.txt`(일본어) / `input/rag_zh.txt`(중국어)
- `**Q:**` / `**A:**` / `**F:**` 같은 마크다운 표식은 `rag/rag.py`의 검색 로직이 그대로
  찾아야 하므로 번역하지 않고, 그 안의 실제 질문/답변 문장만 번역합니다.
- `input/rag.txt` 내용을 새로 추가하거나 수정했을 때만 다시 실행하면 됩니다 (바뀐 게 없으면
  재실행 불필요).
- 서버는 사용자가 고른 언어에 맞춰 `input/rag_<lang>.txt`를 읽으므로, 번역 파일을 갱신하지
  않으면 새 FAQ 문항이 외국어 사용자에게는 검색되지 않습니다.

---

## 실행

```bash
cd voice-chatbot
NV=$(python -c "import nvidia; print(nvidia.__path__[0])")
LD_LIBRARY_PATH="$NV/cublas/lib:$NV/cudnn/lib" python main.py
```

브라우저에서 `http://localhost:8000` 접속 → 언어 선택 화면(`/`)에서 언어를 고르면
`/chat?lang=ko`(선택한 언어) 채팅 화면으로 이동합니다.

최초 기동 시 아바타 전처리와 스톡 토킹 클립 생성이 진행되어 1~2분 정도 걸릴 수
있습니다(캐시가 만들어지면 이후 재시작은 몇 초 안에 끝납니다).

### MuseTalk 단독 추론

```bash
cd MuseTalk
sh inference.sh v1.5 normal
```

---

## 외부에 공개하기 (선택, Cloudflare Tunnel)

서버는 기본적으로 `localhost:8000`에서만 열립니다. GPU 서버가 원격/사내망에 있어서
다른 사람이 브라우저로 직접 접속할 수 없는 경우, Cloudflare Tunnel(`cloudflared`)로
임시 공개 URL을 만들어 공유할 수 있습니다. 별도 도메인이나 계정 없이 몇 초 만에
`https://xxxx.trycloudflare.com` 형태의 주소가 생깁니다.

### 설치

```bash
# Debian/Ubuntu
curl -L --output cloudflared.deb \
  https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
sudo dpkg -i cloudflared.deb
```

다른 OS는 [cloudflared 공식 설치 가이드](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)를 참고하세요.

### 실행

`main.py`가 이미 떠 있는 상태에서, **새 터미널**을 열어 실행합니다.

```bash
cloudflared tunnel --url http://localhost:8000
```

터미널에 출력되는 `https://xxxx-xxxx.trycloudflare.com` 형태의 주소를 브라우저에서 열면
로컬 서버와 동일한 화면(언어 선택 → 채팅)이 보입니다. 이 주소를 다른 사람에게 공유하면
바로 접속할 수 있습니다.

> 이 방식(Quick Tunnel)은 무료이고 계정이 필요 없지만, `cloudflared` 프로세스를 실행
> 중인 동안만 URL이 유효하고 재시작할 때마다 주소가 바뀝니다. 고정 주소가 필요하면
> Cloudflare 계정으로 Named Tunnel을 설정하세요.

---

## 전체 명령어 요약 (Cheat Sheet)

처음 설치부터 서버 실행까지, 위에서 설명한 명령어를 순서대로 모으면 다음과 같습니다.

```bash
# 0) Conda 환경
conda create -n musetalk -c conda-forge --override-channels python=3.10
conda activate musetalk

# 1) PyTorch (MuseTalk 호환 버전 고정)
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118

# 2) MuseTalk 의존성
pip install -r MuseTalk/requirements.txt
pip install -U openmim
mim install mmengine mmcv==2.0.1 mmdet==3.1.0 mmpose==1.1.0
pip install "setuptools<81"

# 3) 모델 가중치 다운로드
sh MuseTalk/download_weights.sh

# 4) 챗봇 의존성 + faster-whisper GPU용 CUDA 12 라이브러리
pip install -r voice-chatbot/requirements.txt
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12

# 5) 환경 변수 (GPT API 키)
cp voice-chatbot/.env.example voice-chatbot/.env
# .env 파일에 OPENAI_API_KEY 입력

# 6) QA 데이터 준비 (한국어 외 3개 언어 변환 + 체크인 정보 샘플 생성)
cd voice-chatbot
python rag/translate_rag.py
python generate_reservations.py

# 7) 서버 실행
NV=$(python -c "import nvidia; print(nvidia.__path__[0])")
LD_LIBRARY_PATH="$NV/cublas/lib:$NV/cudnn/lib" python main.py
```

이후 브라우저에서 `http://localhost:8000`에 접속하면 됩니다.

---

## 파이프라인

**음성 경로**
```
브라우저(마이크) → STT(faster-whisper, 선택한 언어)
    → RAG 검색(임베딩 유사도) + 예약 조회(이름 인식) → LLM(GPT-4o-mini, 선택한 언어로 응답)
    → 문장별 TTS(OpenAI) → 스톡 토킹 클립(오디오 길이에 맞춰 재생) → 브라우저(영상+음성)
```

**타이핑 경로** (`static/index.html`의 텍스트 입력창)
```
브라우저(타이핑) → RAG 검색 + 예약 조회 → LLM → 브라우저(텍스트만, 영상/음성 없음)
```

두 경로 모두 같은 RAG 검색·LLM·예약 조회 로직을 공유합니다.

### 다국어 지원 동작 방식

- `/`에서 한/영/일/중 중 언어를 선택하면 `lang` 파라미터로 채팅 페이지에 전달됩니다.
- UI 문구는 `static/index.html`의 `I18N` 객체에서 언어별로 관리합니다.
- 서버는 접속 시 `set_language` 메시지로 언어를 전달받아, 그 언어의 RAG 파일
  (`rag/rag_<lang>.txt`)·LLM 응답 언어·STT 인식 언어를 전환합니다.

---

## 예약 조회(체크인 정보) 기능

- `input/reservations.json`에 가상 고객 12명의 예약/체크인 정보가 들어 있습니다
  (`input/스테이네오_체크인API_명세_20251014.xlsx`의 필드 구조를 따름).
- 발화에 등록된 고객 이름이 나오면 `reservations.py`가 해당 고객의 실제
  예약 데이터를 찾아 LLM 컨텍스트로 전달합니다.
- 한 번 이름이 확인되면 세션에 기억해, 이름을 반복하지 않는 후속 질문
  ("그럼 며칠 묵어요?" 등)에도 같은 고객 기준으로 답합니다("초기화" 시 리셋).
- 등록되지 않은 이름은 예약 정보를 지어내지 않고 정중히 추가 정보를 요청합니다.
- 고객 명단/날짜를 바꾸려면 `generate_reservations.py`를 수정 후 재실행하세요.

---

## 성능 평가

서버(`main.py`)가 `localhost:8000`에 떠 있는 상태에서 실행합니다. 평가 스크립트와 결과물은
**모두 `voice-chatbot/eval/` 폴더 안에** 모여 있고, 실행도 그 안에서 합니다. 자동 평가는
크게 **타이핑 테스트 버전**(`evaluate.py`, STT/TTS/립싱크 없이 텍스트 QA만 순수 측정)과
**음성 테스트 버전**(`evaluate_voice.py`, 실제 마이크 발화처럼 음성으로 전체 경로를
측정)의 2가지이며, 두 결과 모두 사람이 보기 편하도록 **엑셀(.xlsx) 파일로도 함께
저장**됩니다.

```bash
cd voice-chatbot/eval
```

### 1. 타이핑 테스트 버전 (텍스트 QA 성능)

```bash
python evaluate.py --lang ko   # ko/en/ja/zh 중 선택
python evaluate.py --lang en --task newblanc_room,newblanc_facility  # 카테고리 필터
python evaluate.py --lang ja --limit 10                              # 문항 수 제한
```

측정 지표: 정답률, 검색 정확도(Retrieval Hit Rate), 오류/무응답률, 응답 지연시간
(평균/p50/p90/최대).

결과 저장: `eval/eval_results_<lang>.json` + **`eval/eval_results_<lang>.xlsx`**
(엑셀은 "요약" 시트와 문항별 "결과" 시트 2개로 구성됩니다.)

### 2. 음성 테스트 버전 (음성 파이프라인 성능)

STT→RAG→LLM→TTS→립싱크 전체 경로를 실제 마이크 발화처럼 통과시켜, 사용자가 체감하는
진짜 종단 지연과 STT 인식 정확도까지 측정합니다.

```bash
# 1) 평가용 질문 음성 생성 (최초 1회, 언어별 OpenAI TTS로 합성 → eval/eval_audio/)
python generate_eval_audio.py

# 2) 음성 파이프라인 종합 평가
python evaluate_voice.py --lang ko   # ko/en/ja/zh
```

측정 지표: 정답률, 검색 정확도, STT 평균 유사도(WER 근사), 오류/무응답률, STT/첫 응답/전체
응답 지연시간(평균·p90 등).

결과 저장: `eval/eval_voice_results_<lang>.json` + **`eval/eval_voice_results_<lang>.xlsx`**
(마찬가지로 "요약" + "결과" 2개 시트)

다른 TTS 엔진/목소리로 만든 외부 음성으로도 강건성(목소리가 달라져도 성능이 유지되는지)을
확인할 수 있습니다. `eval/tts_neural.zip`에 샘플 외부 음성이 포함되어 있습니다.

```bash
# voice-chatbot/eval 안에서 실행 (최초 1회, 외부 음성 압축 해제 → eval/eval_audio_neural/)
mkdir -p ./_unzip_tmp && unzip tts_neural.zip -d ./_unzip_tmp
mv ./_unzip_tmp/tts_neural eval_audio_neural && rm -rf ./_unzip_tmp

python evaluate_voice_external.py --audio-dir eval_audio_neural --lang ko
```

> 음성 평가용 산출물인 `eval/eval_audio/`, `eval/eval_audio_neural/`,
> `eval/eval_voice_results_*.json`, `eval/eval_voice_results_*.xlsx`는 재실행하면 다시
> 만들어지는 산출물이라 `.gitignore`에서 제외되어 있습니다.

### 3. (부가) 예약 조회 성능

```bash
# voice-chatbot/eval 안에서 실행
python evaluate_reservations.py
```

측정 지표: 이름 인식률, 데이터 정확도, 멀티턴 유지율, 미등록 고객 환각 의심률.
결과는 `eval/eval_reservations_results.json`에 저장됩니다.

**최근 실측 결과 (2026-09-06, 뉴 블랑 FAQ 57문항 기준)**

| 언어 | 정답률 | 검색 정확도 | 평균 응답시간 |
|---|---:|---:|---:|
| 한국어 | 94.7% | 96.5% | 1.15초 |
| 영어 | 91.2% | 100% | 1.12초 |
| 일본어 | 98.2% | 100% | 1.02초 |
| 중국어 | 91.2% | 100% | 0.98초 |

예약 조회: 이름 인식률/데이터 정확도/멀티턴 유지율 100%, 미등록 고객 환각 의심률 0%,
평균 응답시간 0.82초.

> BLEU는 이 시스템(참고 답변을 그대로 옮기지 않고 자기 말로 요약하도록 설계됨)에는
> 적합하지 않아 지표에서 제외했습니다 - 표현이 다르면 내용이 맞아도 n-gram이 거의
> 안 겹쳐 지표가 무의미해집니다. 정답 여부는 LLM 채점(의미 일치)으로 판단합니다.

---

## 테스트

GPU와 API 없이 서버 프로토콜(문장 단위 전송, 타이핑 질문, 오류 처리)을 검증하려면:

```bash
python3 -m unittest discover -s voice-chatbot/tests -v
```

---

## 참고

- [MuseTalk](https://github.com/TMElyralab/MuseTalk)
- [MuseTalk Paper](https://arxiv.org/abs/2410.10122)
