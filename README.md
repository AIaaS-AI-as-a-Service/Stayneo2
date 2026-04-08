# 26y_musetalk

오디오 기반 실시간 립싱크 영상 생성 플랫폼. MuseTalk 모델과 대화형 음성 챗봇 웹 인터페이스를 결합한 프로젝트입니다.

---

## 프로젝트 구조

```
26y_musetalk/
├── MuseTalk/              # 립싱크 추론 및 학습 프레임워크
│   ├── app.py             # Gradio 웹 데모
│   ├── train.py           # 학습 스크립트
│   ├── inference.sh       # 추론 실행 쉘 스크립트
│   ├── train.sh           # 학습 실행 쉘 스크립트
│   ├── download_weights.sh # 모델 가중치 다운로드
│   ├── configs/           # 추론 및 학습 설정 파일
│   ├── musetalk/          # 핵심 MuseTalk 패키지
│   │   ├── models/        # UNet, VAE, SyncNet 모델
│   │   ├── whisper/       # Whisper 오디오 인코더
│   │   └── utils/         # 전처리, 오디오 처리, 블렌딩 유틸
│   ├── scripts/           # 추론/전처리 엔트리포인트
│   ├── models/            # 사전학습 가중치 디렉토리
│   ├── data/              # 샘플 영상 및 오디오
│   └── results/           # 추론 결과 출력 디렉토리
│
└── voice-chatbot/         # 대화형 음성 챗봇 웹 애플리케이션
    ├── main.py            # FastAPI WebSocket 서버 (진입점)
    ├── musetalk_engine.py # MuseTalk 립싱크 엔진 래퍼
    ├── llm.py             # GPT 스트리밍 엔진
    ├── stt.py             # Whisper 음성 인식 (STT)
    ├── tts.py             # OpenAI TTS 음성 합성
    ├── requirements.txt   # 챗봇 의존성
    └── static/            # 웹 정적 파일 (HTML, 아바타 이미지/영상)
```

---

## 주요 기능

- **MuseTalk 립싱크**: 오디오에 맞춰 얼굴 영상의 입 모양을 실시간으로 생성 (30fps+)
- **다국어 지원**: 한국어, 영어, 중국어, 일본어
- **음성 챗봇 파이프라인**:
  - 음성 입력 → STT (Whisper) → LLM (GPT-4o-mini) → TTS (OpenAI) → MuseTalk 립싱크 영상
- **두 가지 모델 버전**: v1.0 (경량), v1.5 (GAN + 퍼셉추얼 + 싱크 손실 적용, 권장)

---

## 시스템 요구사항

- Python 3.10+
- CUDA 11.7+ (GPU 가속)
- FFmpeg

---

## 설치

### 1. Conda 환경 생성

```bash
conda create -n MuseTalk python=3.10
conda activate MuseTalk
```

### 2. PyTorch 설치

```bash
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
    --index-url https://download.pytorch.org/whl/cu118
```

### 3. MuseTalk 의존성 설치

```bash
pip install -r MuseTalk/requirements.txt

pip install -U openmim
mim install mmengine mmcv==2.0.1 mmdet==3.1.0 mmpose==1.1.0
```

### 4. FFmpeg 경로 설정

```bash
export FFMPEG_PATH=/path/to/ffmpeg
```

### 5. 모델 가중치 다운로드

```bash
sh MuseTalk/download_weights.sh
```

### 6. 챗봇 의존성 설치

```bash
cd voice-chatbot
pip install -r requirements.txt
```

---

## 사용 방법

### MuseTalk 추론

```bash
cd MuseTalk

# v1.5 일반 추론
sh inference.sh v1.5 normal

# v1.5 실시간 추론
sh inference.sh v1.5 realtime

# Gradio 웹 데모
python app.py --use_float16
```

### 음성 챗봇 실행

```bash
cd voice-chatbot

export OPENAI_API_KEY="sk-..."

python main.py
# 브라우저에서 http://localhost:8000 접속
```

---

## 설정

### 추론 설정 (`configs/inference/test.yaml`)

| 파라미터 | 설명 |
|----------|------|
| `video_path` | 입력 영상 또는 이미지 경로 |
| `audio_path` | 립싱크할 오디오 파일 경로 |
| `bbox_shift` | 바운딩 박스 조정값 (-9 ~ 9, 입 개방도 조절) |

### 실시간 추론 설정 (`configs/inference/realtime.yaml`)

| 파라미터 | 설명 |
|----------|------|
| `preparation` | True: 새 아바타 전처리, False: 기존 아바타 재사용 |
| `video_path` | 아바타 소스 영상 |
| `audio_clips` | 순차 재생할 오디오 파일 목록 |

### 챗봇 서버 설정 (`voice-chatbot/main.py`)

| 변수 | 설명 |
|------|------|
| `AVATAR_VIDEO` | 아바타 영상 파일 경로 |
| `DEVICE` | `"cuda"` 또는 `"cpu"` |
| `OPENAI_API_KEY` | OpenAI API 키 (필수) |

---

## 학습

```bash
cd MuseTalk

# 데이터 전처리
python -m scripts.preprocess --config ./configs/training/preprocess.yaml

# Stage 1 학습 (L1 + VGG 퍼셉추얼 손실)
sh train.sh stage1

# Stage 2 학습 (GAN + 싱크 손실 추가)
sh train.sh stage2
```

---

## 모델 아키텍처

- **오디오 인코더**: Whisper-tiny (동결) — 다국어 오디오 특징 추출
- **이미지 인코더/디코더**: Stable Diffusion VAE (동결) — 잠재 공간에서 처리
- **생성 모델**: UNet + 오디오 임베딩 크로스 어텐션 융합
- **v1.5 추가 손실**: GAN 손실 + 립싱크 동기화 손실 (LatentSync 기반)

---

## 음성 챗봇 파이프라인

```
브라우저 (WebRTC 음성 입력)
    ↓
WebSocket → STT (Whisper)
    ↓
LLM (GPT-4o-mini, 스트리밍)
    ↓
TTS (OpenAI)
    ↓
MuseTalk Engine (JPEG 프레임 생성)
    ↓
브라우저 Canvas 렌더링 (25fps)
```

---

## 의존성

### MuseTalk

| 패키지 | 버전 |
|--------|------|
| torch | 2.0.1 |
| diffusers | 0.30.2 |
| transformers | 4.39.2 |
| opencv-python | 4.9.0.80 |
| gradio | 5.24.0 |
| librosa | 0.11.0 |

### Voice Chatbot

| 패키지 | 용도 |
|--------|------|
| fastapi | 웹 서버 |
| openai | GPT / TTS API |
| openai-whisper | 음성 인식 |
| uvicorn | ASGI 서버 |

---

## 참고

- [MuseTalk GitHub](https://github.com/TMElyralab/MuseTalk)
- [MuseTalk 기술 보고서](https://arxiv.org/abs/2410.10122)
