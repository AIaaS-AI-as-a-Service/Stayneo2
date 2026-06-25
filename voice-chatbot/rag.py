"""
RAG - rag.txt에서 유사 질문을 찾아 컨텍스트 반환
"""

import json
import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def _extract_qf(user_value: str) -> str:
    """Q/A/F 포맷에서 Q와 F 텍스트 추출"""
    q = re.search(r'\*\*Q:\*\*\s*(.+?)(?:\n|$)', user_value)
    f = re.search(r'\*\*F:\*\*\s*(.+?)(?:\n|$)', user_value)
    parts = []
    if q:
        parts.append(q.group(1).strip())
    if f:
        parts.append(f.group(1).strip())
    return " ".join(parts)


def _jaccard(a: str, b: str) -> float:
    """음절 단위 Jaccard 유사도"""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


class RAGEngine:
    def __init__(self, rag_path: str):
        with open(rag_path, encoding="utf-8") as f:
            data = json.load(f)

        self.entries = []
        for item in data:
            convs = {c["from"]: c["value"] for c in item["conversations"]}
            question_text = _extract_qf(convs.get("user", ""))
            answer_text = convs.get("assistant", "")
            if question_text and answer_text:
                self.entries.append({"question": question_text, "answer": answer_text})

        logger.info(f"RAG 로드 완료: {len(self.entries)}개 항목")

    def retrieve(self, query: str, top_k: int = 2, threshold: float = 0.2) -> Optional[str]:
        """유사 질문 검색 후 컨텍스트 문자열 반환 (없으면 None)"""
        if not self.entries:
            return None

        scored = sorted(
            self.entries,
            key=lambda e: _jaccard(query, e["question"]),
            reverse=True,
        )

        results = [e for e in scored[:top_k] if _jaccard(query, e["question"]) >= threshold]
        if not results:
            return None

        lines = [f"- 질문: {e['question']}\n  답변: {e['answer']}" for e in results]
        context = "\n".join(lines)
        logger.info(f"RAG 검색 결과: {len(results)}건 매칭")
        return context
