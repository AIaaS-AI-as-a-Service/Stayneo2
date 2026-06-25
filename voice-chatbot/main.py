"""
실시간 음성 챗봇 서버 (MuseTalk 립싱크 포함)
흐름: 마이크 → STT → GPT(스트리밍) → TTS → MuseTalk → 비디오 프레임 + 오디오 → 브라우저
"""

import asyncio
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from stt import STTEngine
from llm import LLMEngine
from tts import TTSEngine
from musetalk_engine import MuseTalkEngine
from rag import RAGEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

CHATBOT_ROOT = os.path.dirname(os.path.abspath(__file__))

app = FastAPI()
app.mount("/static", StaticFiles(directory=os.path.join(CHATBOT_ROOT, "static")), name="static")

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
DEVICE = "cuda"

# 아바타 설정
AVATAR_ID = "custom_image"
AVATAR_VIDEO = os.path.join(CHATBOT_ROOT, "static", "image2_cropped.mp4")

stt_engine: STTEngine = None
tts_engine: TTSEngine = None
musetalk_engine: MuseTalkEngine = None
rag_engine: RAGEngine = None
executor = ThreadPoolExecutor(max_workers=2)

RAG_PATH = os.path.join(CHATBOT_ROOT, "rag.txt")


@app.on_event("startup")
async def startup():
    global stt_engine, tts_engine, musetalk_engine, rag_engine
    loop = asyncio.get_event_loop()
    logger.info("모델 로딩 시작...")

    stt_engine = await loop.run_in_executor(
        executor, lambda: STTEngine(model_size="small", device=DEVICE)
    )
    tts_engine = TTSEngine(api_key=OPENAI_API_KEY)
    if os.path.exists(RAG_PATH):
        rag_engine = RAGEngine(RAG_PATH)

    musetalk_engine = await loop.run_in_executor(
        executor, lambda: MuseTalkEngine(device=DEVICE)
    )
    await loop.run_in_executor(
        executor,
        lambda: musetalk_engine.prepare_avatar(AVATAR_ID, AVATAR_VIDEO),
    )

    logger.info("모델 로딩 완료")


@app.get("/")
async def index():
    from fastapi.responses import FileResponse
    return FileResponse(os.path.join(CHATBOT_ROOT, "static", "index.html"))


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    logger.info("WebSocket 연결됨")

    llm = LLMEngine(api_key=OPENAI_API_KEY)
    loop = asyncio.get_event_loop()
    pending_mime = "audio/webm"

    try:
        while True:
            message = await ws.receive()

            if "text" in message:
                try:
                    data = json.loads(message["text"])
                    if data.get("type") == "reset":
                        llm.reset()
                        await ws.send_json({"type": "reset_ok"})
                    elif data.get("type") == "audio_mime":
                        pending_mime = data.get("mime", "audio/webm")
                except Exception:
                    pass
                continue

            if message.get("type") == "websocket.disconnect":
                break

            audio_bytes = message.get("bytes")
            if not audio_bytes:
                logger.warning(f"알 수 없는 메시지: {list(message.keys())}")
                continue

            # 1. STT
            mime = pending_mime
            await ws.send_json({"type": "status", "msg": "transcribing"})
            text = await loop.run_in_executor(
                executor, lambda: stt_engine.transcribe(audio_bytes, mime=mime)
            )
            if not text:
                await ws.send_json({"type": "status", "msg": "no_speech"})
                continue

            await ws.send_json({"type": "transcript", "text": text})
            await ws.send_json({"type": "status", "msg": "generating"})

            # 2. RAG 컨텍스트 검색 후 GPT 응답 수집
            rag_context = rag_engine.retrieve(text) if rag_engine else None

            def _collect_llm():
                return " ".join(llm.stream(text, context=rag_context)).strip()

            full_text = await loop.run_in_executor(executor, _collect_llm)

            if not full_text:
                await ws.send_json({"type": "status", "msg": "no_speech"})
                continue

            await ws.send_json({"type": "status", "msg": "processing"})

            # 3. TTS + MuseTalk 한 번에 처리
            def _process():
                mp3 = tts_engine.synthesize(full_text)
                frames, _ = musetalk_engine.audio_to_frames(mp3)
                return mp3, frames

            mp3_bytes, frames = await loop.run_in_executor(executor, _process)

            # 4. 전체 전송
            await ws.send_json({
                "type": "response",
                "text": full_text,
                "fps": musetalk_engine.fps,
                "frame_count": len(frames),
            })
            for frame in frames:
                await ws.send_bytes(b'\x02' + frame)
            await ws.send_bytes(b'\x01' + mp3_bytes)
            await ws.send_json({"type": "done"})

    except WebSocketDisconnect:
        logger.info("WebSocket 연결 종료")
    except Exception as e:
        logger.error(f"오류: {e}", exc_info=True)
        try:
            await ws.send_json({"type": "error", "msg": str(e)})
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
