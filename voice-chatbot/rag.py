"""
RAG - rag.txt에서 임베딩 기반 의미 유사도로 유사 질문을 찾아 컨텍스트 반환

이전엔 문자(음절) 단위 Jaccard 유사도를 썼는데, 질문이 10개(비슷한 템플릿)일 때는
괜찮았지만 67개로 늘고 표현이 다양해지자 조사/어미 같은 흔한 글자가 겹치는 걸로
오매칭되는 문제가 있었다 (예: "승강기가 몇 대 있나요?" -> "라운지가 있나요?" 매칭).
OpenAI 임베딩 코사인 유사도로 바꿔서 뜻이 비슷한 질문을 찾도록 했다.
"""

import hashlib
import json
import logging
import os
import pickle
import re
from typing import Optional

import numpy as np
from openai import OpenAI

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "text-embedding-3-small"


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


class RAGEngine:
    def __init__(self, rag_path: str, api_key: str):
        with open(rag_path, encoding="utf-8") as f:
            raw = f.read()
        data = json.loads(raw)

        self.entries = []
        for item in data:
            convs = {c["from"]: c["value"] for c in item["conversations"]}
            question_text = _extract_qf(convs.get("user", ""))
            answer_text = convs.get("assistant", "")
            if question_text and answer_text:
                self.entries.append({"question": question_text, "answer": answer_text})

        self.client = OpenAI(api_key=api_key)
        self.embeddings = self._load_or_build_embeddings(rag_path, raw)
        logger.info(f"RAG 로드 완료: {len(self.entries)}개 항목 (임베딩 기반 검색)")

    def _embed(self, texts: list[str]) -> np.ndarray:
        response = self.client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
        vecs = np.array([d.embedding for d in response.data], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return vecs / norms

    def _load_or_build_embeddings(self, rag_path: str, raw_text: str) -> np.ndarray:
        """rag.txt 내용이 바뀌면 해시가 달라져 캐시를 자동으로 다시 만든다."""
        cache_path = rag_path + ".embcache.pkl"
        content_hash = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            if cached.get("hash") == content_hash:
                return cached["embeddings"]

        logger.info(f"RAG 임베딩 생성 중: {len(self.entries)}개")
        embeddings = self._embed([e["question"] for e in self.entries])
        with open(cache_path, "wb") as f:
            pickle.dump({"hash": content_hash, "embeddings": embeddings}, f)
        return embeddings

    def retrieve(self, query: str, top_k: int = 2, threshold: float = 0.3) -> Optional[str]:
        """유사 질문 검색 후 컨텍스트 문자열 반환 (없으면 None)"""
        if not self.entries:
            return None

        query_vec = self._embed([query])[0]
        sims = self.embeddings @ query_vec
        order = np.argsort(-sims)[:top_k]
        results = [(self.entries[i], float(sims[i])) for i in order if sims[i] >= threshold]
        if not results:
            return None

        lines = [f"- 질문: {e['question']}\n  답변: {e['answer']}" for e, _ in results]
        context = "\n".join(lines)
        logger.info(
            "RAG 검색 결과: %d건 매칭 (유사도 %s)",
            len(results), [round(s, 3) for _, s in results],
        )
        return context
