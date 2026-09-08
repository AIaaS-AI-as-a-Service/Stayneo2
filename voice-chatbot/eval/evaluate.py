"""
QA 시트(rag.txt) 기준 자동 평가 스크립트.

흐름:
  1. rag.txt의 각 질문을 LLM으로 자연스럽게 paraphrase(다른 표현으로 재작성)한다.
     실제 시험에서 examiner가 시트 문구를 그대로 안 읽고 자기 말로 물을 것이므로,
     검색 정확도를 의미 있게 측정하려면 원문 그대로 질의하면 안 된다(항상 100% 매칭됨).
  2. 각 paraphrase를 실행 중인 서버에 text_query로 보내 답변과 지연시간을 수집한다.
  3. RAGEngine.retrieve()를 직접 호출해 정답 항목이 실제로 검색됐는지 확인한다.
  4. LLM 채점(judge)으로 답변이 QA 시트 정답과 사실상 일치하는지 판정한다.
  5. 5개 대표 지표를 집계해서 출력하고 상세 결과를 JSON + 엑셀(.xlsx)로 저장한다.

BLEU는 이 시스템(참고 답변을 그대로 옮기지 않고 자기 말로 요약하도록 지시함)에는
적합하지 않아 사용하지 않는다 - 표현이 달라지면 내용이 맞아도 n-gram이 거의 안 겹쳐
지표가 무의미해지므로, 정답률은 LLM 채점(의미 일치 여부)만으로 판단한다.

사용법 (voice-chatbot 서버가 이미 localhost:8000에 떠 있어야 함):
  python evaluate.py [--lang ko|en|ja|zh] [--task newblanc_intro,newblanc_room,...] [--limit N]
"""

import argparse
import asyncio
import json
import os
import re
import statistics
import sys
import time

import websockets
from dotenv import load_dotenv
from openai import OpenAI

ROOT = os.path.dirname(os.path.abspath(__file__))          # voice-chatbot/eval (평가 결과 저장 위치)
APP_ROOT = os.path.dirname(ROOT)                            # voice-chatbot (앱 코드/데이터 위치)
sys.path.insert(0, os.path.join(APP_ROOT, "rag"))           # rag/rag.py를 rag 모듈로 import
INPUT_DIR = os.path.join(APP_ROOT, "input")                 # voice-chatbot/input (QA/체크인 데이터)
load_dotenv(os.path.join(APP_ROOT, ".env"))

from rag import RAGEngine  # noqa: E402  (dotenv 로드 이후 import)
from xlsx_export import save_results_xlsx  # noqa: E402

RAG_PATHS = {
    "ko": os.path.join(INPUT_DIR, "rag.txt"),
    "en": os.path.join(INPUT_DIR, "rag_en.txt"),
    "ja": os.path.join(INPUT_DIR, "rag_ja.txt"),
    "zh": os.path.join(INPUT_DIR, "rag_zh.txt"),
}
LANGUAGE_NAMES = {"ko": "Korean", "en": "English", "ja": "Japanese", "zh": "Simplified Chinese"}
JUDGE_MODEL = "gpt-4o-mini"
WS_URL = "ws://localhost:8000/ws"


def _extract_q(user_value: str) -> str:
    m = re.search(r'\*\*Q:\*\*\s*(.+?)(?:\n|$)', user_value)
    return m.group(1).strip() if m else ""


def load_entries(rag_path: str, task_filter=None):
    with open(rag_path, encoding="utf-8") as f:
        data = json.load(f)
    entries = []
    for item in data:
        if task_filter and item.get("task") not in task_filter:
            continue
        convs = {c["from"]: c["value"] for c in item["conversations"]}
        q = _extract_q(convs.get("user", ""))
        a = convs.get("assistant", "")
        if q and a:
            entries.append({"id": item["id"], "task": item.get("task", ""), "question": q, "answer": a})
    return entries



def paraphrase_questions(client: OpenAI, questions: list[str], lang: str) -> list[str]:
    lang_name = LANGUAGE_NAMES.get(lang, "Korean")
    numbered = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions))
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        response_format={"type": "json_object"},
        messages=[{
            "role": "user",
            "content": (
                f"Rewrite each of the following {lang_name} questions with the same meaning but "
                f"different wording/word order, as a real person would naturally ask. Keep the "
                "exact count and order. Respond ONLY as JSON "
                '{"paraphrases": ["...", ...]}.\n\n' + numbered
            ),
        }],
    )
    result = json.loads(resp.choices[0].message.content)
    paraphrases = result["paraphrases"]
    assert len(paraphrases) == len(questions), f"개수 불일치: {len(paraphrases)} != {len(questions)}"
    return paraphrases


def judge_answer(client: OpenAI, question: str, reference: str, actual: str) -> dict:
    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        response_format={"type": "json_object"},
        messages=[{
            "role": "user",
            "content": (
                "너는 챗봇 답변을 채점하는 평가자다. 아래 질문에 대한 '정답(기준 답변)'과 "
                "'챗봇 답변'을 비교해서, 챗봇 답변이 기준 답변의 핵심 사실(숫자, 위치, 시간, 정책 등)과 "
                "어긋나지 않고 질문에 실제로 답했는지 판정하라. 표현이 다르거나 짧아도 사실이 "
                "일치하면 correct다. 숫자/사실이 다르거나 질문에 답하지 않았으면 incorrect다.\n\n"
                f"질문: {question}\n기준 답변: {reference}\n챗봇 답변: {actual}\n\n"
                'JSON {"correct": true/false, "reason": "한 문장 이유"} 형식으로만 답하라.'
            ),
        }],
    )
    return json.loads(resp.choices[0].message.content)


async def ask_text_query(ws, question: str, timeout: float = 30.0) -> dict:
    t0 = time.perf_counter()
    await ws.send(json.dumps({"type": "text_query", "text": question}))
    answer = ""

    async def _recv_loop():
        nonlocal answer
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("type") == "response":
                answer = msg.get("text", "")
            elif msg.get("type") == "error":
                return msg.get("msg")
            elif msg.get("type") == "done":
                return None

    try:
        error = await asyncio.wait_for(_recv_loop(), timeout=timeout)
    except asyncio.TimeoutError:
        return {"answer": answer, "latency_s": time.perf_counter() - t0, "error": "timeout"}
    return {"answer": answer, "latency_s": time.perf_counter() - t0, "error": error}


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", default="ko", choices=list(RAG_PATHS.keys()), help="평가할 언어")
    parser.add_argument("--task", help="쉼표로 구분된 task 필터 (예: newblanc_room,newblanc_facility)")
    parser.add_argument("--limit", type=int, help="테스트할 최대 문항 수")
    args = parser.parse_args()
    task_filter = set(args.task.split(",")) if args.task else None
    lang = args.lang
    rag_path = RAG_PATHS[lang]

    entries = load_entries(rag_path, task_filter)
    if args.limit:
        entries = entries[: args.limit]
    print(f"[{lang}] 평가 대상: {len(entries)}문항")

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    rag_engine = RAGEngine(rag_path, api_key=os.environ["OPENAI_API_KEY"])

    print("질문 paraphrase 생성 중...")
    paraphrases = paraphrase_questions(client, [e["question"] for e in entries], lang)

    results = []
    async with websockets.connect(WS_URL, max_size=None) as ws:
        await ws.send(json.dumps({"type": "set_language", "lang": lang}))
        for i, (entry, pq) in enumerate(zip(entries, paraphrases)):
            retrieved = rag_engine.retrieve(pq)
            retrieval_hit = bool(retrieved) and entry["question"] in retrieved

            r = await ask_text_query(ws, pq)
            verdict = {"correct": False, "reason": "응답 없음/오류"}
            if not r["error"] and r["answer"].strip():
                verdict = judge_answer(client, pq, entry["answer"], r["answer"])

            row = {
                "id": entry["id"], "task": entry["task"],
                "original_question": entry["question"], "paraphrase": pq,
                "reference_answer": entry["answer"], "bot_answer": r["answer"],
                "latency_s": round(r["latency_s"], 3), "error": r["error"],
                "retrieval_hit": retrieval_hit,
                "correct": verdict.get("correct", False), "judge_reason": verdict.get("reason", ""),
            }
            results.append(row)
            status = "O" if row["correct"] else "X"
            print(f"[{i+1}/{len(entries)}] {status} ({row['latency_s']}s, 검색{'O' if retrieval_hit else 'X'}) {pq}")

    n = len(results)
    latencies = [r["latency_s"] for r in results if not r["error"]]
    summary = {
        "언어": lang,
        "총 문항": n,
        "정답률": round(sum(r["correct"] for r in results) / n, 3) if n else 0,
        "검색 정확도(Retrieval Hit Rate)": round(sum(r["retrieval_hit"] for r in results) / n, 3) if n else 0,
        "오류/무응답률": round(sum(bool(r["error"]) for r in results) / n, 3) if n else 0,
        "지연시간_평균(s)": round(statistics.mean(latencies), 3) if latencies else None,
        "지연시간_p50(s)": round(statistics.median(latencies), 3) if latencies else None,
        "지연시간_p90(s)": round(sorted(latencies)[int(len(latencies) * 0.9)], 3) if latencies else None,
        "지연시간_최대(s)": round(max(latencies), 3) if latencies else None,
    }

    out_path = os.path.join(ROOT, f"eval_results_{lang}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)

    xlsx_path = os.path.join(ROOT, f"eval_results_{lang}.xlsx")
    save_results_xlsx(xlsx_path, summary, results)

    print("\n=== 요약 ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\n상세 결과 저장: {out_path}")
    print(f"엑셀 결과 저장: {xlsx_path}")


if __name__ == "__main__":
    asyncio.run(main())
