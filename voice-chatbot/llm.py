"""
GPT API - 스트리밍 응답
"""

import logging
from typing import Iterator
from openai import OpenAI

logger = logging.getLogger(__name__)


class LLMEngine:
    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.history: list[dict] = []
        self.system_prompt = "당신은 친절한 AI 어시스턴트입니다. 간결하고 자연스러운 한국어로 대답하세요. 대답은 1-2문장 이내로 간결하게 대답하세요."

    def stream(self, user_text: str, context: str = None) -> Iterator[str]:
        """
        사용자 텍스트 입력 → GPT 스트리밍 응답 (문장 단위로 yield)
        context: RAG로 검색된 참고 답변 (있을 때만 시스템 프롬프트에 추가)
        """
        self.history.append({"role": "user", "content": user_text})

        system = self.system_prompt
        if context:
            system += (
                "\n\n아래는 유사한 질문에 대한 참고 답변입니다. "
                "관련 질문이면 이를 바탕으로 답변하세요:\n" + context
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
