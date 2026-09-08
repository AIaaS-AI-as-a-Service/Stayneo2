"""
input/스테이네오_체크인API_명세_20251014.xlsx의 필드 구조에 맞춰 가상 고객 예약 데이터를 생성한다.
(1.예약 검색 + 3.체크인 결과 조회 시트의 필드를 하나의 레코드로 합쳤다.)
실행하면 input/reservations.json을 (다시) 만든다 - 고객명/날짜를 바꾸고 싶으면 여기서 수정 후 재실행.
"""

import json
import os
import random
from datetime import date, timedelta

random.seed(42)

ROOT = os.path.dirname(os.path.abspath(__file__))          # voice-chatbot (코드 위치)
OUT_PATH = os.path.join(ROOT, "input", "reservations.json")

TODAY = date(2026, 9, 6)

GUEST_NAMES = [
    "이상민", "정화용", "고예진", "김정년", "오수진", "김지훈",
    "조연경", "박소영", "김희지", "김민재", "장도영", "정송희",
]

ROOM_TYPES = [
    ("SDK", "Standard King"), ("SDT", "Standard Twin"),
    ("LCS", "Luxury Casual"), ("LEC", "Luxury Economy"),
    ("LSU", "Luxury Suite"), ("HCS", "Handicap Suite"),
    ("FSU", "Family Suite"), ("BKS", "Balcony King Suite"),
    ("BFS", "Balcony Family Suite"), ("QSU", "Quad Suite"),
    ("STD", "Studio Double"), ("STS", "Studio Single"),
]

# (도착일 오프셋, 숙박일수, 상태) - 다양한 상황을 섞는다: 진행중 숙박/오늘 체크인/미래 예약/체크아웃 완료
SCENARIOS = [
    (-1, 3, "체크인완료"),   # 어제 체크인, 진행중
    (0, 2, "체크인완료"),    # 오늘 체크인
    (0, 1, "예약확정"),      # 오늘 도착 예정(데이유스성 1박), 아직 체크인 전
    (2, 2, "예약확정"),      # 며칠 뒤 도착 예정
    (5, 3, "예약확정"),      # 다음 주 예약
    (-3, 3, "체크아웃완료"),  # 이미 체크아웃함
    (-2, 4, "체크인완료"),   # 장기 투숙중
    (1, 1, "예약확정"),
    (-1, 2, "체크인완료"),
    (3, 2, "예약확정"),
    (-5, 2, "체크아웃완료"),
    (0, 3, "체크인완료"),
]


def make_phone():
    return f"010-{random.randint(1000,9999)}-{random.randint(1000,9999)}"


def main():
    records = []
    for i, (name, (offset, nights, status)) in enumerate(zip(GUEST_NAMES, SCENARIOS)):
        arr = TODAY + timedelta(days=offset)
        dep = arr + timedelta(days=nights)
        resv_dt = arr - timedelta(days=random.randint(3, 30))
        rm_code, rm_name = random.choice(ROOM_TYPES)
        records.append({
            "resvNo": f"R{arr.strftime('%Y%m')}{i+1:03d}",
            "resvStat": {"예약확정": "CONFIRMED", "체크인완료": "CHECKED_IN", "체크아웃완료": "CHECKED_OUT"}[status],
            "resvStatNm": status,
            "resvUserNm": name,
            "perNm": name,
            "resvDt": resv_dt.isoformat(),
            "arrDt": arr.isoformat(),
            "depDt": dep.isoformat(),
            "ntDay": nights,
            "rmTpCd": rm_code,
            "rmTpCdNm": rm_name,
            "rmNo": str(random.randint(2, 18) * 100 + random.randint(1, 20)),
            "perTelNo": make_phone(),
            "perAdultQty": random.choice([1, 1, 2, 2, 2, 3]),
            "perChildQty": random.choice([0, 0, 0, 1, 2]),
        })

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"today": TODAY.isoformat(), "reservations": records}, f, ensure_ascii=False, indent=2)
    print(f"저장 완료: {OUT_PATH} ({len(records)}건)")


if __name__ == "__main__":
    main()
