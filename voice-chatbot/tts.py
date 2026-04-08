"""
OpenAI TTS - 텍스트를 음성으로 변환 (한국어 자연스러운 발음)
"""

import logging
from openai import OpenAI

logger = logging.getLogger(__name__)

# 사용 가능한 목소리: alloy, echo, fable, onyx, nova, shimmer
DEFAULT_VOICE = "nova"


class TTSEngine:
    def __init__(self, api_key: str, voice: str = DEFAULT_VOICE):
        self.client = OpenAI(api_key=api_key)
        self.voice = voice
        logger.info(f"OpenAI TTS 초기화 완료 (voice: {voice})")

    def synthesize(self, text: str) -> bytes:
        """
        텍스트 → MP3 바이트
        """
        response = self.client.audio.speech.create(
            model="tts-1",
            voice=self.voice,
            input=text,
            response_format="mp3",
        )
        return response.content
