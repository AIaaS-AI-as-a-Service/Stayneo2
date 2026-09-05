"""
Whisper STT - 음성을 텍스트로 변환 (faster-whisper, CTranslate2 기반)
"""

import logging
import tempfile
import os
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


class STTEngine:
    def __init__(self, model_size: str = "base", device: str = "cuda"):
        self.device = device
        compute_type = "float16" if device == "cuda" else "int8"
        logger.info(f"Whisper 모델 로딩: {model_size} (compute_type={compute_type})")
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)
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
            # vad_filter: 무음/배경음 구간을 미리 걸러내 Whisper 계열 모델이
            # 그런 구간에서 학습 데이터의 문장을 지어내는(hallucination) 걸 방지한다.
            segments, _ = self.model.transcribe(
                tmp_path,
                language=language,
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            text = "".join(segment.text for segment in segments).strip()
            logger.info(f"STT 결과: {text}")
            return text
        finally:
            os.unlink(tmp_path)
