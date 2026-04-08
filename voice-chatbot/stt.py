"""
Whisper STT - 음성을 텍스트로 변환
"""

import logging
import tempfile
import os
import whisper

logger = logging.getLogger(__name__)


class STTEngine:
    def __init__(self, model_size: str = "base", device: str = "cuda"):
        self.device = device
        logger.info(f"Whisper 모델 로딩: {model_size}")
        self.model = whisper.load_model(model_size, device=device)
        logger.info("Whisper 로드 완료")

    def transcribe(self, audio_bytes: bytes, language: str = "ko", mime: str = "audio/webm") -> str:
        """
        오디오 바이트 (WebM/MP4/OGG 등) → 텍스트
        ffmpeg을 통해 자동 디코딩
        """
        ext_map = {
            "audio/webm": ".webm",
            "audio/mp4": ".mp4",
            "audio/ogg": ".ogg",
            "audio/wav": ".wav",
        }
        ext = ext_map.get(mime.split(";")[0].strip(), ".webm")
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as f:
            f.write(audio_bytes)
            tmp_path = f.name

        try:
            result = self.model.transcribe(
                tmp_path,
                language=language,
                fp16=(self.device == "cuda"),
            )
            text = result["text"].strip()
            logger.info(f"STT 결과: {text}")
            return text
        finally:
            os.unlink(tmp_path)
