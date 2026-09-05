"""
GPT API - 스트리밍 응답
"""

import logging
from typing import Iterator
from openai import OpenAI

logger = logging.getLogger(__name__)

LANGUAGE_NAMES = {
    "ko": "Korean",
    "en": "English",
    "ja": "Japanese",
    "zh": "Simplified Chinese",
}


class LLMEngine:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini", language: str = "ko"):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.history: list[dict] = []
        self.language = language
        lang_name = LANGUAGE_NAMES.get(language, "Korean")
        # 프롬프트 자체는 영어로 둔다 - GPT는 영어 지시를 안정적으로 따르고,
        # 실제 답변 언어만 lang_name으로 지정하면 되므로 언어별로 번역해둘 필요가 없다.
        self.system_prompt = (
            "You are a dedicated AI concierge agent for 'New Blanc Central Myeongdong' Hotel. "
            "Answer questions about the hotel's introduction, rooms, location/transportation, "
            "facilities, and check-in accurately and politely. If a question is unrelated to the "
            "hotel, politely say you cannot help with that. "
            f"Respond ONLY in {lang_name}, concisely in 1-2 short sentences."
        )

    def stream(self, user_text: str, context: str = None) -> Iterator[str]:
        """
        사용자 텍스트 입력 → GPT 스트리밍 응답 (문장 단위로 yield)
        context: RAG로 검색된 참고 답변 (있을 때만 시스템 프롬프트에 추가)
        """
        self.history.append({"role": "user", "content": user_text})

        system = self.system_prompt
        if context:
            lang_name = LANGUAGE_NAMES.get(self.language, "Korean")
            system += (
                "\n\nBelow is reference Q&A context that may be relevant. If relevant, use it as "
                "the basis for your answer, but do not copy it verbatim - summarize only the key "
                f"facts in 1-2 short sentences, in {lang_name}:\n" + context
            )

        messages = [{"role": "system", "content": system}] + self.history

        stream = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True,
        )

        sentence_delimiters = {".", "!", "?", "。", "！", "？", "\n"}
        buffer = ""
        full_response = ""

        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta is None:
                continue

            buffer += delta
            full_response += delta

            # 문장 구분자가 나오면 즉시 yield → TTS가 바로 처리 가능
            while True:
                idx = -1
                for i, ch in enumerate(buffer):
                    if ch in sentence_delimiters:
                        idx = i
                        break
                if idx == -1:
                    break
                sentence = buffer[: idx + 1].strip()
                buffer = buffer[idx + 1 :]
                if sentence:
                    yield sentence

        # 남은 버퍼
        if buffer.strip():
            yield buffer.strip()

        self.history.append({"role": "assistant", "content": full_response})
        logger.info(f"GPT 응답 완료: {full_response[:80]}...")

    def reset(self):
        self.history.clear()
