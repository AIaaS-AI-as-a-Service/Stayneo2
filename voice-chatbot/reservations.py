"""
가상 고객 예약/체크인 데이터 조회 (스테이네오_체크인API_명세_20251014.xlsx의 필드를 따름).
질문 텍스트에 등록된 투숙객 이름이 들어있으면 그 사람의 실제 예약 정보를 찾아
LLM 컨텍스트로 제공한다 - RAG(FAQ)와 별도로, 개인 예약 질문에 실제 데이터로 답하기 위함.
"""

import json
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class ReservationEngine:
    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.today = data.get("today")
        self.reservations = data["reservations"]
        # 이름이 긴 것부터 검사해 짧은 이름이 다른 이름의 일부처럼 오매칭되는 걸 줄인다.
        self.names = sorted({r["perNm"] for r in self.reservations}, key=len, reverse=True)
        logger.info(f"예약 데이터 로드 완료: {len(self.reservations)}건")

    def find_by_name(self, text: str) -> Optional[dict]:
        """질문 텍스트에 등록된 투숙객 이름이 포함되어 있으면 그 예약 레코드를 반환한다."""
        for name in self.names:
            if name in text:
                for r in self.reservations:
                    if r["perNm"] == name:
                        return r
        return None

    def format_context(self, record: dict) -> str:
        return (
            "[Guest reservation record - this is real, authoritative data for this specific "
            "guest. Use it exactly for any question about their check-in/check-out/room/stay, "
            f"instead of general hotel info. Today's date is {self.today}.]\n"
            f"- Guest name: {record['perNm']}\n"
            f"- Reservation No: {record['resvNo']}\n"
            f"- Status: {record['resvStatNm']}\n"
            f"- Arrival date: {record['arrDt']}\n"
            f"- Departure date: {record['depDt']}\n"
            f"- Nights: {record['ntDay']}\n"
            f"- Room type: {record['rmTpCdNm']}\n"
            f"- Room number: {record['rmNo']}\n"
            f"- Adults: {record['perAdultQty']}, Children: {record['perChildQty']}"
        )
