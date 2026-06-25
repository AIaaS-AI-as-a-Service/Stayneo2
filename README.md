# Stayneo2 - AI Voice Chatbot with Lip-sync Avatar

실시간 음성 대화와 립싱크 아바타를 결합한 AI 챗봇 시스템입니다.  
음성 입력을 인식하고, AI가 응답을 생성한 뒤, 아바타의 입 모양을 실시간으로 동기화하여 자연스러운 대화 경험을 제공합니다.

---

## 프로젝트 구조

```
├── MuseTalk/              # 립싱크 추론 프레임워크
│   ├── app.py             # Gradio 웹 데모
│   ├── train.py           # 학습 스크립트
│   ├── inference.sh       # 추론 실행
│   ├── configs/           # 추론 및 학습 설정
│   ├── musetalk/          # 핵심 패키지 (UNet, VAE, 유틸리티)
│   └── models/            # 사전학습 가중치 (다운로드 필요)
│
└── voice-chatbot/         # 음성 챗봇 웹 애플리케이션
    ├── main.py            # FastAPI WebSocket 서버
    ├── stt.py             # Whisper 음성 인식 (STT)
    ├── llm.py             # GPT 스트리밍 응답
    ├── tts.py             # OpenAI TTS 음성 합성
    ├── rag.py             # RAG 기반 컨텍스트 검색
    ├── musetalk_engine.py # MuseTalk 립싱크 엔진
    └── static/            # 웹 프론트엔드
```

---

## 주요 기능

- **실시간 립싱크**: 오디오에 맞춰 아바타 입 모양을 자동 생성 (25fps)
- **음성 대화 파이프라인**: 음성 입력 → STT → LLM → TTS → 립싱크 아바타
- **RAG 지원**: 사전 정의된 Q&A 데이터 기반 맥락 응답
- **WebSocket 기반**: 브라우저에서 실시간 양방향 통신

---

## 시스템 요구사항

- Python 3.10+
- CUDA 11.7+ (GPU 필수)
- FFmpeg

---

## 설치

### 1. Conda 환경 생성

```bash
conda create -n musetalk python=3.10
conda activate musetalk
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

### 4. 모델 가중치 다운로드

```bash
sh MuseTalk/download_weights.sh
```

### 5. 챗봇 의존성 설치

```bash
pip install -r voice-chatbot/requirements.txt
```

### 6. 환경 변수 설정

```bash
cp voice-chatbot/.env.example voice-chatbot/.env
# .env 파일에 OpenAI API 키를 입력하세요
```

---

## 실행

### 음성 챗봇

```bash
cd voice-chatbot
python main.py
# 브라우저에서 http://localhost:8000 접속
```

### MuseTalk 단독 추론

```bash
cd MuseTalk
sh inference.sh v1.5 normal
```

---

## 파이프라인

```
브라우저 (마이크 입력)
    ↓ WebSocket
STT (Whisper) → 텍스트 변환
    ↓
RAG 컨텍스트 검색
    ↓
LLM (GPT-4o-mini) → 응답 생성
    ↓
TTS (OpenAI) → 음성 합성
    ↓
MuseTalk → 립싱크 프레임 생성
    ↓
브라우저 Canvas 렌더링 + 오디오 재생
```

---

## 참고

- [MuseTalk](https://github.com/TMElyralab/MuseTalk)
- [MuseTalk Paper](https://arxiv.org/abs/2410.10122)
