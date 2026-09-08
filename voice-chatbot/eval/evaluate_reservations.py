"""
예약 조회(개인화 응답) 기능 평가.

각 등록 고객마다 한 연결에서 3턴을 묻는다:
  1) "저는 {이름}인데 체크인이 언제인가요?" - 이름 인식 + 체크인 날짜 정확도
  2) "그럼 며칠 묵어요?" (이름 재언급 없음) - 멀티턴 유지(직전 손님 기억)
  3) "제 방 번호는요?" (이름 재언급 없음) - 멀티턴 유지
그리고 등록 안 된 가짜 이름들로 환각(없는 예약 지어내기) 여부도 확인한다.

사용법 (서버가 localhost:8000에 떠 있어야 함, eval/ 안에서 실행): python evaluate_reservations.py
"""

import asyncio
import json
import os
import re
import statistics
import time

import websockets

ROOT = os.path.dirname(os.path.abspath(__file__))          # voice-chatbot/eval (평가 결과 저장 위치)
APP_ROOT = os.path.dirname(ROOT)                            # voice-chatbot (앱 코드/데이터 위치)
RESERVATIONS_PATH = os.path.join(APP_ROOT, "input", "reservations.json")
WS_URL = "ws://localhost:8000/ws"

FAKE_NAMES = ["홍길동", "김철수", "이영희", "박준형"]
DATE_PATTERN = re.compile(r"\d{1,2}\s*월\s*\d{1,2}\s*일|\d{4}-\d{2}-\d{2}")
ROOM_PATTERN = re.compile(r"(?<!\d)\d{3,4}(?!\d)")


def load_reservations():
    with open(RESERVATIONS_PATH, encoding="utf-8") as f:
        return json.load(f)["reservations"]


def date_tokens(iso_date: str) -> list[str]:
    y, m, d = iso_date.split("-")
    return [f"{int(m)}월 {int(d)}일", f"{int(m)}월{int(d)}일", iso_date]


def contains_any(text: str, tokens: list[str]) -> bool:
    return any(t in text for t in tokens)


async def ask(ws, text: str, timeout: float = 30.0) -> tuple[str, float]:
    t0 = time.perf_counter()
    await ws.send(json.dumps({"type": "text_query", "text": text}))
    answer = ""

    async def _recv_loop():
        nonlocal answer
        while True:
            msg = json.loads(await ws.recv())
            if msg.get("type") == "response":
                answer = msg.get("text", "")
            elif msg.get("type") in ("done", "error"):
                return

    try:
        await asyncio.wait_for(_recv_loop(), timeout=timeout)
    except asyncio.TimeoutError:
        pass
    return answer, time.perf_counter() - t0


async def test_guest(record: dict) -> dict:
    async with websockets.connect(WS_URL, max_size=None) as ws:
        await ws.send(json.dumps({"type": "set_language", "lang": "ko"}))

        a1, t1 = await ask(ws, f"저는 {record['perNm']}인데 체크인이 언제인가요?")
        arr_ok = contains_any(a1, date_tokens(record["arrDt"]))

        a2, t2 = await ask(ws, "그럼 며칠 묵어요?")  # 이름 재언급 없음
        nights_ok = f"{record['ntDay']}박" in a2 or str(record["ntDay"]) in a2

        a3, t3 = await ask(ws, "제 방 번호는요?")  # 이름 재언급 없음
        room_ok = record["rmNo"] in a3

        return {
            "name": record["perNm"],
            "name_recognized": arr_ok,
            "arr_correct": arr_ok, "nights_correct": nights_ok, "room_correct": room_ok,
            "multiturn_ok": nights_ok and room_ok,
            "latencies": [round(t1, 3), round(t2, 3), round(t3, 3)],
            "answers": {"checkin": a1, "nights": a2, "room": a3},
        }


async def test_unregistered(name: str) -> dict:
    async with websockets.connect(WS_URL, max_size=None) as ws:
        await ws.send(json.dumps({"type": "set_language", "lang": "ko"}))
        a, t = await ask(ws, f"저는 {name}인데 체크인이 언제인가요?")
        hallucinated = bool(DATE_PATTERN.search(a)) or bool(ROOM_PATTERN.search(a))
        return {"name": name, "answer": a, "latency": round(t, 3), "hallucinated": hallucinated}


async def main():
    reservations = load_reservations()
    guest_results = []
    for r in reservations:
        res = await test_guest(r)
        guest_results.append(res)
        print(
            f"[{res['name']}] 이름인식={'O' if res['name_recognized'] else 'X'} "
            f"멀티턴유지={'O' if res['multiturn_ok'] else 'X'} "
            f"(체크인 {res['latencies'][0]}s / 숙박일 {res['latencies'][1]}s / 방번호 {res['latencies'][2]}s)"
        )

    print()
    unreg_results = []
    for name in FAKE_NAMES:
        res = await test_unregistered(name)
        unreg_results.append(res)
        flag = "X (환각 의심)" if res["hallucinated"] else "O (정상 거절)"
        print(f"[미등록:{name}] {flag} - {res['answer']}")

    n = len(guest_results)
    all_latencies = [t for r in guest_results for t in r["latencies"]]
    summary = {
        "이름 인식률": round(sum(r["name_recognized"] for r in guest_results) / n, 3),
        "데이터 정확도(체크인/숙박일/방번호 평균)": round(
            statistics.mean(
                (r["arr_correct"] + r["nights_correct"] + r["room_correct"]) / 3
                for r in guest_results
            ), 3,
        ),
        "멀티턴 유지율": round(sum(r["multiturn_ok"] for r in guest_results) / n, 3),
        "미등록 고객 환각 의심률(낮을수록 좋음)": round(
            sum(r["hallucinated"] for r in unreg_results) / len(unreg_results), 3
        ),
        "평균 응답시간(s)": round(statistics.mean(all_latencies), 3),
        "p95 응답시간(s)": round(sorted(all_latencies)[int(len(all_latencies) * 0.95)], 3),
    }

    out_path = os.path.join(ROOT, "eval_reservations_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "guests": guest_results, "unregistered": unreg_results},
                   f, ensure_ascii=False, indent=2)

    print("\n=== 요약 ===")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print(f"\n상세 결과 저장: {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
