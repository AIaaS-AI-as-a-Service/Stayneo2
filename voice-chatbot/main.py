"""
실시간 음성 챗봇 서버 (MuseTalk 립싱크 포함)
흐름: 마이크 → STT → GPT(스트리밍) → TTS → MuseTalk → 비디오 프레임 + 오디오 → 브라우저
"""

import asyncio
import io
import json
import logging
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from pydub import AudioSegment

CHATBOT_ROOT = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(CHATBOT_ROOT, ".env"))
sys.path.insert(0, os.path.join(CHATBOT_ROOT, "rag"))  # rag/rag.py를 rag 모듈로 import

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from stt import STTEngine
from llm import LLMEngine
from tts import TTSEngine
from musetalk_engine import MuseTalkEngine
from rag import RAGEngine
from reservations import ReservationEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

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
rag_engines: dict[str, RAGEngine] = {}
reservation_engine: ReservationEngine = None
# GPU/네트워크 바운드 작업(STT, TTS+립싱크) 전용 풀. LLM 스트림 소비와 풀을 분리해
# 문장 생성이 GPU 작업 뒤에서 대기하며 지연되는 것을 막는다.
gpu_executor = ThreadPoolExecutor(max_workers=3)
llm_executor = ThreadPoolExecutor(max_workers=1)

SUPPORTED_LANGUAGES = ("ko", "en", "ja", "zh")
INPUT_DIR = os.path.join(CHATBOT_ROOT, "input")             # QA/체크인 데이터 (input/)
RAG_PATHS = {
    "ko": os.path.join(INPUT_DIR, "rag.txt"),
    "en": os.path.join(INPUT_DIR, "rag_en.txt"),
    "ja": os.path.join(INPUT_DIR, "rag_ja.txt"),
    "zh": os.path.join(INPUT_DIR, "rag_zh.txt"),
}
RESERVATIONS_PATH = os.path.join(INPUT_DIR, "reservations.json")


@app.on_event("startup")
async def startup():
    global stt_engine, tts_engine, musetalk_engine, reservation_engine
    loop = asyncio.get_event_loop()
    logger.info("모델 로딩 시작...")

    stt_engine = await loop.run_in_executor(
        gpu_executor, lambda: STTEngine(model_size="small", device=DEVICE)
    )
    tts_engine = TTSEngine(api_key=OPENAI_API_KEY)
    for lang, path in RAG_PATHS.items():
        if os.path.exists(path):
            rag_engines[lang] = RAGEngine(path, api_key=OPENAI_API_KEY)
        else:
            logger.warning(f"RAG 파일 없음, 건너뜀: {path}")
    if os.path.exists(RESERVATIONS_PATH):
        reservation_engine = ReservationEngine(RESERVATIONS_PATH)

    musetalk_engine = await loop.run_in_executor(
        gpu_executor, lambda: MuseTalkEngine(device=DEVICE)
    )
    await loop.run_in_executor(
        gpu_executor,
        lambda: musetalk_engine.prepare_avatar(AVATAR_ID, AVATAR_VIDEO),
    )

    # 응답마다 실시간으로 립싱크 GPU 추론을 돌리는 대신, 다양한 문장으로
    # 미리 몇 개의 '말하는' 스톡 클립을 만들어두고 응답 시엔 오디오 길이에
    # 맞춰 재사용한다 (발음 정확도 대신 지연을 크게 줄이는 트레이드오프).
    # 이 과정에서 첫 클립의 GPU 추론이 CUDA/cuDNN 워밍업도 함께 흡수한다.
    await loop.run_in_executor(gpu_executor, _prepare_stock_talking)

    # STT는 매 응답마다 실제로 호출되므로 별도로 한 번 워밍업해둔다.
    await loop.run_in_executor(gpu_executor, _warmup_stt)

    logger.info("모델 로딩 완료")


STOCK_TALKING_PHRASES = [
    "네, 말씀해주셔서 감사합니다.",
    "잠시만 기다려 주시면 확인해서 안내드리겠습니다.",
    "네, 도와드릴 수 있습니다. 궁금한 점이 있으시면 말씀해주세요.",
    "죄송하지만 다시 한 번 말씀해 주시겠어요?",
    "네, 알겠습니다. 좋은 하루 보내세요.",
    "필요하신 부분이 있으면 언제든지 편하게 말씀해 주세요.",
]


def _prepare_stock_talking():
    if musetalk_engine.has_stock_talking_cache(AVATAR_ID):
        musetalk_engine.prepare_stock_talking(AVATAR_ID, [])
        return
    mp3s = [tts_engine.synthesize(p) for p in STOCK_TALKING_PHRASES]
    musetalk_engine.prepare_stock_talking(AVATAR_ID, mp3s)


def _warmup_stt():
    t0 = time.perf_counter()
    silence = AudioSegment.silent(duration=1000, frame_rate=16000)
    wav_buf = io.BytesIO()
    silence.export(wav_buf, format="wav")
    stt_engine.transcribe(wav_buf.getvalue(), mime="audio/wav")
    logger.info("STT 워밍업 완료 (%.1fms)", (time.perf_counter() - t0) * 1000)


@app.get("/")
async def language_select():
    from fastapi.responses import FileResponse
    return FileResponse(os.path.join(CHATBOT_ROOT, "static", "language.html"))


@app.get("/chat")
async def index():
    from fastapi.responses import FileResponse
    return FileResponse(os.path.join(CHATBOT_ROOT, "static", "index.html"))


def build_context(
    text: str, lang: str, current_guest: dict | None
) -> tuple[str | None, dict | None]:
    """FAQ(RAG) 컨텍스트 + 투숙객의 실제 예약 정보를 합쳐서 반환한다.
    이번 발화에 등록된 이름이 나오면 그 손님으로 갱신하고, 안 나오면(예: "그럼 며칠
    묵어요?" 같은 후속 질문) 직전에 확인된 손님을 그대로 이어서 사용한다.
    반환값: (컨텍스트 문자열 또는 None, 갱신된 current_guest)
    """
    parts = []
    guest = current_guest
    if reservation_engine:
        record = reservation_engine.find_by_name(text)
        if record:
            guest = record
        if guest:
            parts.append(reservation_engine.format_context(guest))
    active_rag = rag_engines.get(lang)
    rag_context = active_rag.retrieve(text) if active_rag else None
    if rag_context:
        parts.append(rag_context)
    return ("\n\n".join(parts) if parts else None), guest


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    logger.info("WebSocket 연결됨")

    lang = "ko"
    llm = LLMEngine(api_key=OPENAI_API_KEY, language=lang)
    loop = asyncio.get_event_loop()
    pending_mime = "audio/webm"
    current_guest = None  # 대화 중 이름이 확인된 투숙객 (후속 질문에서도 이어서 사용)

    async def handle_text_query(text: str):
        """타이핑으로 들어온 질문: STT와 TTS/립싱크 없이 텍스트로만 답한다."""
        nonlocal current_guest
        await ws.send_json({"type": "transcript", "text": text})
        await ws.send_json({"type": "status", "msg": "generating"})
        rag_context, current_guest = build_context(text, lang, current_guest)

        def run_llm():
            return " ".join(llm.stream(text, context=rag_context))

        answer = await loop.run_in_executor(llm_executor, run_llm)
        if answer.strip():
            await ws.send_json({"type": "response", "segment": 0, "text": answer})
        await ws.send_json({"type": "done"})

    try:
        while True:
            message = await ws.receive()

            if "text" in message:
                try:
                    data = json.loads(message["text"])
                    if data.get("type") == "reset":
                        llm.reset()
                        current_guest = None
                        await ws.send_json({"type": "reset_ok"})
                    elif data.get("type") == "audio_mime":
                        pending_mime = data.get("mime", "audio/webm")
                    elif data.get("type") == "set_language":
                        new_lang = data.get("lang", "ko")
                        if new_lang in SUPPORTED_LANGUAGES:
                            lang = new_lang
                            llm = LLMEngine(api_key=OPENAI_API_KEY, language=lang)
                    elif data.get("type") == "text_query":
                        text = (data.get("text") or "").strip()
                        if text:
                            await handle_text_query(text)
                except Exception:
                    pass
                continue

            if message.get("type") == "websocket.disconnect":
                break

            audio_bytes = message.get("bytes")
            if not audio_bytes:
                logger.warning(f"알 수 없는 메시지: {list(message.keys())}")
                continue

            started = time.perf_counter()
            def elapsed_ms():
                return round((time.perf_counter() - started) * 1000, 1)

            await ws.send_json({"type": "status", "msg": "transcribing"})
            text = await loop.run_in_executor(
                gpu_executor,
                lambda: stt_engine.transcribe(audio_bytes, mime=pending_mime, language=lang),
            )
            logger.info("timing stt_done_ms=%s", elapsed_ms())
            if not text:
                await ws.send_json({"type": "status", "msg": "no_speech"})
                continue

            await ws.send_json({"type": "transcript", "text": text})
            await ws.send_json({"type": "status", "msg": "generating"})
            rag_context, current_guest = build_context(text, lang, current_guest)
            logger.info("timing retrieval_done_ms=%s", elapsed_ms())

            # LLM 수신과 음성/영상 생성을 겹치되 대기 문장 수를 제한한다.
            sentences = asyncio.Queue(maxsize=2)
            end = object()
            iterator = iter(llm.stream(text, context=rag_context))

            async def produce():
                try:
                    while True:
                        sentence = await loop.run_in_executor(
                            llm_executor, lambda: next(iterator, end)
                        )
                        await sentences.put(sentence)
                        if sentence is end:
                            break
                except Exception as exc:
                    await sentences.put(exc)

            producer = asyncio.create_task(produce())
            segment = 0
            try:
                while True:
                    sentence = await sentences.get()
                    if sentence is end:
                        break
                    if isinstance(sentence, Exception):
                        raise sentence
                    if segment == 0:
                        logger.info("timing first_sentence_ms=%s", elapsed_ms())

                    def process(sentence=sentence):
                        t0 = time.perf_counter()
                        mp3 = tts_engine.synthesize(sentence)
                        t1 = time.perf_counter()
                        # 실시간 GPU 립싱크 추론 대신, 오디오 길이만 계산해서(GPU 불필요)
                        # 미리 만들어둔 스톡 토킹 클립 중 하나를 그 길이에 맞춰 재사용한다.
                        duration_s = len(AudioSegment.from_mp3(io.BytesIO(mp3))) / 1000.0
                        frames = musetalk_engine.stock_frames_for_duration(duration_s)
                        return mp3, frames, {
                            "tts_ms": round((t1 - t0) * 1000, 1),
                            "lipsync_ms": round((time.perf_counter() - t1) * 1000, 1),
                        }

                    mp3_bytes, frames, timings = await loop.run_in_executor(gpu_executor, process)
                    await ws.send_json({
                        "type": "response", "segment": segment, "text": sentence,
                        "fps": musetalk_engine.fps,
                    })
                    for frame in frames:
                        await ws.send_bytes(b'\x02' + frame)
                    await ws.send_bytes(b'\x01' + mp3_bytes)
                    timings["segment_sent_ms"] = elapsed_ms()
                    logger.info("timing segment=%s %s", segment, timings)
                    await ws.send_json({"type": "segment_done", "segment": segment,
                                        "timings": timings})
                    segment += 1
                await ws.send_json({"type": "done"})
            finally:
                producer.cancel()
                await asyncio.gather(producer, return_exceptions=True)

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
