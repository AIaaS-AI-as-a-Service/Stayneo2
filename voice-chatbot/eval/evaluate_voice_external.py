"""
외부에서 만들어진 음성 파일(예: tts_neural/ - 다른 TTS 엔진/목소리로 만든 질문 오디오)로
음성 파이프라인을 평가한다. evaluate_voice.py와 같은 방식(STT→RAG→LLM→TTS→립싱크
전체 경로)으로 측정하되, 우리가 직접 만든 게 아닌 음성이라 "읽은 문장 원문"을 모르므로
STT 유사도는 측정하지 않는다 - 대신 목소리가 달라져도 정답률/검색정확도/지연시간이
비슷하게 유지되는지(파이프라인의 목소리 강건성)를 본다.

입력 폴더 구조: <audio_dir>/<lang>/<id>_<lang>.(mp3|wav) - id는 rag_<lang>.txt의 id와 매칭.
(eval/tts_neural.zip을 --audio-dir 경로에 압축 해제해서 쓰면 된다. README 참고.)

사용법 (voice-chatbot 서버가 이미 localhost:8000에 떠 있어야 함, eval/ 안에서 실행):
  python evaluate_voice_external.py --audio-dir eval_audio_neural --lang ko [--limit N]
"""

import argparse
import asyncio
import glob
import io
import json
import os
import re
import statistics
import sys

import websockets
from dotenv import load_dotenv
from openai import OpenAI
from pydub import AudioSegment

ROOT = os.path.dirname(os.path.abspath(__file__))          # voice-chatbot/eval (평가 결과 저장 위치)
APP_ROOT = os.path.dirname(ROOT)                            # voice-chatbot (앱 코드/데이터 위치)
sys.path.insert(0, os.path.join(APP_ROOT, "rag"))           # rag/rag.py를 rag 모듈로 import
load_dotenv(os.path.join(APP_ROOT, ".env"))

from evaluate import RAG_PATHS, judge_answer  # noqa: E402
from evaluate_voice import ask_voice  # noqa: E402
from rag import RAGEngine  # noqa: E402

WS_URL = "ws://localhost:8000/ws"


def _extract_q(user_value: str) -> str:
    m = re.search(r'\*\*Q:\*\*\s*(.+?)(?:\n|$)', user_value)
    return m.group(1).strip() if m else ""


def load_all_entries_by_id(rag_path: str) -> dict:
    """task 필터 없이 rag_<lang>.txt의 모든 항목을 id로 조회 가능하게 로드한다
    (tts_neural에는 체크인 문항도 섞여 있어서 카테고리 제한이 없어야 한다)."""
    with open(rag_path, encoding="utf-8") as f:
        data = json.load(f)
    by_id = {}
    for item in data:
        convs = {c["from"]: c["value"] for c in item["conversations"]}
        q = _extract_q(convs.get("user", ""))
        a = convs.get("assistant", "")
        if q and a:
            by_id[item["id"]] = {"task": item.get("task", ""), "question": q, "answer": a}
    return by_id


def to_wav_bytes(path: str) -> bytes:
    audio = AudioSegment.from_file(path)
    buf = io.BytesIO()
    audio.export(buf, format="wav")
    return buf.getvalue()


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", default="eval_audio_neural", help="eval/ 기준 상대경로")
    parser.add_argument("--lang", default="ko", choices=list(RAG_PATHS.keys()))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    lang = args.lang

    entries_by_id = load_all_entries_by_id(RAG_PATHS[lang])
    lang_dir = os.path.join(ROOT, args.audio_dir, lang)
    files = sorted(glob.glob(os.path.join(lang_dir, f"*_{lang}.*")))
    items = []
    for path in files:
        fid = os.path.basename(path).split(f"_{lang}.")[0]
        if fid in entries_by_id:
            items.append({"id": fid, "path": path, **entries_by_id[fid]})
        else:
            print(f"  [경고] rag_{lang}.txt에 없는 id, 건너뜀: {fid}")
    if args.limit:
        items = items[: args.limit]
    print(f"[{lang}] 외부 음성 평가 대상: {len(items)}문항 ({args.audio_dir})")

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    rag_engine = RAGEngine(RAG_PATHS[lang], api_key=os.environ["OPENAI_API_KEY"])

    results = []
    async with websockets.connect(WS_URL, max_size=None) as ws:
        await ws.send(json.dumps({"type": "set_language", "lang": lang}))
        for i, item in enumerate(items):
            wav_bytes = to_wav_bytes(item["path"])
            r = await ask_voice(ws, wav_bytes)

            retrieved = rag_engine.retrieve(r["transcript"]) if r["transcript"] else None
            retrieval_hit = bool(retrieved) and item["question"] in retrieved

            verdict = {"correct": False, "reason": "응답 없음/오류"}
            if not r["error"] and r["answer"].strip():
                verdict = judge_answer(client, r["transcript"] or item["question"], item["answer"], r["answer"])

            row = {
                "id": item["id"], "task": item["task"], "file": os.path.basename(item["path"]),
                "stt_transcript": r["transcript"], "reference_answer": item["answer"],
                "bot_answer": r["answer"], "retrieval_hit": retrieval_hit,
                "correct": verdict.get("correct", False), "judge_reason": verdict.get("reason", ""),
                "stt_latency_s": round(r["stt_latency_s"], 3) if r["stt_latency_s"] else None,
                "first_response_latency_s": round(r["first_response_latency_s"], 3) if r["first_response_latency_s"] else None,
                "total_latency_s": round(r["total_latency_s"], 3),
                "error": r["error"],
            }
            results.append(row)
            status = "O" if row["correct"] else "X"
            print(f"[{i+1}/{len(items)}] {status} (첫응답 {row['first_response_latency_s']}s, 전체 {row['total_latency_s']}s) STT: {row['stt_transcript']}")

    n = len(results)
    total_lat = [r["total_latency_s"] for r in results if not r["error"]]
    first_lat = [r["first_response_latency_s"] for r in results if r["first_response_latency_s"] is not None]
    summary = {
        "언어": lang, "총 문항": n, "오디오 출처": args.audio_dir,
        "정답률": round(sum(r["correct"] for r in results) / n, 3) if n else 0,
        "검색 정확도(Retrieval Hit Rate)": round(sum(r["retrieval_hit"] for r in results) / n, 3) if n else 0,
        "오류/무응답률": round(sum(bool(r["error"]) for r in results) / n, 3) if n else 0,
        "첫 응답 평균(s)": round(statistics.mean(first_lat), 3) if first_lat else None,
        "전체 응답 평균(s)": round(statistics.mean(total_lat), 3) if total_lat else None,
        "전체 응답 p90(s)": round(sorted(total_lat)[int(len(total_lat) * 0.9)], 3) if total_lat else None,
    }

    out_path = os.path.join(ROOT, f"eval_voice_results_{lang}_neural.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, ensure_ascii=False, indent=2)

    print("\n=== 요약 ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\n상세 결과 저장: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
