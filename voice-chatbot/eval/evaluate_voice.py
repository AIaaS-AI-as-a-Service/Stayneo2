"""
음성 파이프라인 종합 평가.

evaluate.py(타이핑 경로: STT/TTS/립싱크 제외, LLM+RAG만 순수 측정)와 달리, 이
스크립트는 eval_audio/manifest.json의 음성 파일을 실제 서버에 "말하듯" 보내서
STT → RAG 검색 → LLM → TTS → 립싱크 전체 경로를 그대로 통과시켜 측정한다.
즉 실제 사용자가 마이크로 말했을 때 체감하는 진짜 종단 지연을 잰다.
결과는 JSON + 엑셀(.xlsx)로 저장한다.

사용법 (voice-chatbot 서버가 이미 localhost:8000에 떠 있어야 함):
  python evaluate_voice.py --lang ko [--limit N]
"""

import argparse
import asyncio
import difflib
import json
import os
import statistics
import sys
import time

import websockets
from dotenv import load_dotenv
from openai import OpenAI

ROOT = os.path.dirname(os.path.abspath(__file__))          # voice-chatbot/eval (평가 결과 저장 위치)
APP_ROOT = os.path.dirname(ROOT)                            # voice-chatbot (앱 코드/데이터 위치)
sys.path.insert(0, os.path.join(APP_ROOT, "rag"))           # rag/rag.py를 rag 모듈로 import
load_dotenv(os.path.join(APP_ROOT, ".env"))

from evaluate import RAG_PATHS, judge_answer  # noqa: E402  (dotenv 로드 이후 import)
from rag import RAGEngine  # noqa: E402
from xlsx_export import save_results_xlsx  # noqa: E402

WS_URL = "ws://localhost:8000/ws"
MANIFEST_PATH = os.path.join(ROOT, "eval_audio", "manifest.json")


def text_similarity(a: str, b: str) -> float:
    """STT 인식 결과와 실제로 읽은 문장(paraphrase)의 문자열 유사도(0~1). WER 대용 근사치."""
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


async def ask_voice(ws, wav_bytes: bytes, timeout: float = 60.0) -> dict:
    t0 = time.perf_counter()
    await ws.send(json.dumps({"type": "audio_mime", "mime": "audio/wav"}))
    await ws.send(wav_bytes)

    state = {"transcript": "", "answer_parts": [], "stt_latency": None,
              "first_binary_latency": None, "error": None}

    async def _recv_loop():
        while True:
            msg = await ws.recv()
            if isinstance(msg, (bytes, bytearray)):
                if state["first_binary_latency"] is None:
                    state["first_binary_latency"] = time.perf_counter() - t0
                continue  # 프레임/오디오 바이트 자체는 채점에 필요 없어 그냥 흘려보냄
            data = json.loads(msg)
            mtype = data.get("type")
            if mtype == "transcript":
                state["transcript"] = data.get("text", "")
                state["stt_latency"] = time.perf_counter() - t0
            elif mtype == "response":
                state["answer_parts"].append(data.get("text", ""))
            elif mtype == "status" and data.get("msg") == "no_speech":
                state["error"] = "no_speech"
                return
            elif mtype == "error":
                state["error"] = data.get("msg")
                return
            elif mtype == "done":
                return

    try:
        await asyncio.wait_for(_recv_loop(), timeout=timeout)
    except asyncio.TimeoutError:
        state["error"] = state["error"] or "timeout"

    return {
        "transcript": state["transcript"],
        "answer": " ".join(state["answer_parts"]),
        "stt_latency_s": state["stt_latency"],
        "first_response_latency_s": state["first_binary_latency"],
        "total_latency_s": time.perf_counter() - t0,
        "error": state["error"],
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", default="ko", choices=list(RAG_PATHS.keys()))
    parser.add_argument("--limit", type=int, help="테스트할 최대 문항 수")
    args = parser.parse_args()
    lang = args.lang

    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)
    items = [m for m in manifest if m["lang"] == lang]
    if args.limit:
        items = items[: args.limit]
    print(f"[{lang}] 음성 평가 대상: {len(items)}문항")

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    rag_engine = RAGEngine(RAG_PATHS[lang], api_key=os.environ["OPENAI_API_KEY"])

    results = []
    async with websockets.connect(WS_URL, max_size=None) as ws:
        await ws.send(json.dumps({"type": "set_language", "lang": lang}))
        for i, item in enumerate(items):
            wav_path = os.path.join(ROOT, item["wav_path"])
            with open(wav_path, "rb") as f:
                wav_bytes = f.read()

            r = await ask_voice(ws, wav_bytes)

            stt_sim = text_similarity(r["transcript"], item["paraphrase"])
            retrieved = rag_engine.retrieve(r["transcript"]) if r["transcript"] else None
            retrieval_hit = bool(retrieved) and item["original_question"] in retrieved

            verdict = {"correct": False, "reason": "응답 없음/오류"}
            if not r["error"] and r["answer"].strip():
                verdict = judge_answer(client, item["paraphrase"], item["reference_answer"], r["answer"])

            row = {
                "id": item["id"], "task": item["task"], "paraphrase": item["paraphrase"],
                "stt_transcript": r["transcript"], "stt_similarity": round(stt_sim, 3),
                "reference_answer": item["reference_answer"], "bot_answer": r["answer"],
                "retrieval_hit": retrieval_hit,
                "correct": verdict.get("correct", False), "judge_reason": verdict.get("reason", ""),
                "stt_latency_s": round(r["stt_latency_s"], 3) if r["stt_latency_s"] else None,
                "first_response_latency_s": round(r["first_response_latency_s"], 3) if r["first_response_latency_s"] else None,
                "total_latency_s": round(r["total_latency_s"], 3),
                "error": r["error"],
            }
            results.append(row)
            status = "O" if row["correct"] else "X"
            print(
                f"[{i+1}/{len(items)}] {status} (STT유사도 {row['stt_similarity']}, "
                f"첫응답 {row['first_response_latency_s']}s, 전체 {row['total_latency_s']}s) "
                f"{item['paraphrase']}"
            )

    n = len(results)
    total_lat = [r["total_latency_s"] for r in results if not r["error"]]
    first_lat = [r["first_response_latency_s"] for r in results if r["first_response_latency_s"] is not None]
    stt_lat = [r["stt_latency_s"] for r in results if r["stt_latency_s"] is not None]
    summary = {
        "언어": lang, "총 문항": n,
        "정답률": round(sum(r["correct"] for r in results) / n, 3) if n else 0,
        "검색 정확도(Retrieval Hit Rate)": round(sum(r["retrieval_hit"] for r in results) / n, 3) if n else 0,
        "STT 평균 유사도(WER 근사)": round(statistics.mean(r["stt_similarity"] for r in results), 3) if n else 0,
        "오류/무응답률": round(sum(bool(r["error"]) for r in results) / n, 3) if n else 0,
        "STT 평균(s)": round(statistics.mean(stt_lat), 3) if stt_lat else None,
        "첫 응답 평균(s)": round(statistics.mean(first_lat), 3) if first_lat else None,
        "첫 응답 p90(s)": round(sorted(first_lat)[int(len(first_lat) * 0.9)], 3) if first_lat else None,
        "전체 응답 평균(s)": round(statistics.mean(total_lat), 3) if total_lat else None,
        "전체 응답 p90(s)": round(sorted(total_lat)[int(len(total_lat) * 0.9)], 3) if total_lat else None,
        "전체 응답 최대(s)": round(max(total_lat), 3) if total_lat else None,
    }

    out_path = os.path.join(ROOT, f"eval_voice_results_{lang}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)

    xlsx_path = os.path.join(ROOT, f"eval_voice_results_{lang}.xlsx")
    save_results_xlsx(xlsx_path, summary, results)

    print("\n=== 요약 ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\n상세 결과 저장: {out_path}")
    print(f"엑셀 결과 저장: {xlsx_path}")


if __name__ == "__main__":
    asyncio.run(main())
