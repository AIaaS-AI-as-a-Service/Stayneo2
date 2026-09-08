"""
rag.txt(한국어)를 영어/일본어/중국어로 번역해 rag_en.txt / rag_ja.txt / rag_zh.txt를 만든다.
"**Q:**"/"**F:**" 마크다운 표식은 rag.py의 정규식이 그대로 찾으므로 번역하지 않고,
그 안의 실제 질문/답변 텍스트만 번역한다. 한 번 만들어두면 rag.txt가 바뀔 때만 다시 돌리면 된다.
"""

import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

ROOT = os.path.dirname(os.path.abspath(__file__))          # voice-chatbot/rag (코드 위치)
APP_ROOT = os.path.dirname(ROOT)                            # voice-chatbot (.env 위치)
INPUT_DIR = os.path.join(APP_ROOT, "input")                 # voice-chatbot/input (QA 데이터 위치)
load_dotenv(os.path.join(APP_ROOT, ".env"))

RAG_PATH = os.path.join(INPUT_DIR, "rag.txt")
TARGETS = {
    "en": ("English", os.path.join(INPUT_DIR, "rag_en.txt")),
    "ja": ("Japanese", os.path.join(INPUT_DIR, "rag_ja.txt")),
    "zh": ("Simplified Chinese", os.path.join(INPUT_DIR, "rag_zh.txt")),
}
SYSTEM_TEMPLATES = {
    "en": "Use the Q/A context below to complete a customer-service reply about New Blanc Hotel ({label}).",
    "ja": "以下のQ/Aコンテキストを参考に、ニューブラン・ホテルに関するカスタマーサポートの返答を作成してください（{label}）。",
    "zh": "请参考以下问答内容，为New Blanc酒店（{label}）完成一段客服回复。",
}


def _q_f(user_value: str):
    q = re.search(r'\*\*Q:\*\*\s*(.+?)(?:\n|$)', user_value)
    f = re.search(r'\*\*F:\*\*\s*(.+?)(?:\n|$)', user_value)
    return (q.group(1).strip() if q else ""), (f.group(1).strip() if f else "")


def _translate_chunk(client: OpenAI, texts: list[str], lang_name: str) -> list[str]:
    numbered = "\n".join(f"{i+1}. {t}" for i, t in enumerate(texts))
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        response_format={"type": "json_object"},
        messages=[{
            "role": "user",
            "content": (
                f"Translate each of the following {len(texts)} numbered Korean sentences into "
                f"natural, fluent {lang_name}, one at a time. These are hotel customer-service Q&A "
                "sentences; keep tone polite and concise. Each numbered input must map to exactly one "
                "output string at the same array index (index 0 = item 1, etc.) - do not merge or "
                "split any item. Respond ONLY as JSON with exactly "
                f'{len(texts)} strings: {{"translations": ["...", ...]}}.\n\n' + numbered
            ),
        }],
    )
    result = json.loads(resp.choices[0].message.content)
    return result["translations"]


def translate_texts(client: OpenAI, texts: list[str], lang_name: str, chunk_size: int = 20) -> list[str]:
    out = []
    for i in range(0, len(texts), chunk_size):
        chunk = texts[i : i + chunk_size]
        translated = _translate_chunk(client, chunk, lang_name)
        if len(translated) != len(chunk):
            print(f"  [경고] 청크 {i}: 개수 불일치({len(translated)}!={len(chunk)}), 1개씩 재시도")
            translated = [_translate_chunk(client, [t], lang_name)[0] for t in chunk]
        out.extend(translated)
    assert len(out) == len(texts), f"개수 불일치: {len(out)} != {len(texts)}"
    return out


def main():
    with open(RAG_PATH, encoding="utf-8") as f:
        data = json.load(f)

    # 번역할 텍스트를 순서대로 모으고, 나중에 되돌려 끼울 위치를 기록한다.
    flat_texts = []
    slots = []  # (entry_index, field)  field in {"q", "f", "a"}
    parsed = []
    for item in data:
        convs = {c["from"]: c["value"] for c in item["conversations"]}
        q, f = _q_f(convs.get("user", ""))
        a = convs.get("assistant", "")
        cat_label = item.get("task", "")
        parsed.append({"id": item["id"], "task": item.get("task", ""), "cat_label": cat_label, "q": q, "f": f, "a": a})
        idx = len(parsed) - 1
        if q:
            flat_texts.append(q); slots.append((idx, "q"))
        if f:
            flat_texts.append(f); slots.append((idx, "f"))
        if a:
            flat_texts.append(a); slots.append((idx, "a"))

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    for lang, (lang_name, out_path) in TARGETS.items():
        print(f"=== {lang} ({lang_name}) 번역 중: {len(flat_texts)}개 텍스트 ===")
        translated_flat = translate_texts(client, flat_texts, lang_name)

        translated = [dict(p) for p in parsed]
        for (idx, field), t in zip(slots, translated_flat):
            translated[idx][field] = t

        out_data = []
        for p in translated:
            parts = []
            if p["q"]:
                parts.append(f"**Q:** {p['q']}")
            if p["f"]:
                parts.append(f"**F:** {p['f']}")
            user_value = "\n".join(parts)
            system_value = SYSTEM_TEMPLATES[lang].format(label=p["cat_label"])
            out_data.append({
                "id": p["id"],
                "task": p["task"],
                "conversations": [
                    {"from": "system", "value": system_value},
                    {"from": "user", "value": user_value},
                    {"from": "assistant", "value": p["a"]},
                ],
            })

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, ensure_ascii=False, indent=2)
        print(f"저장 완료: {out_path} ({len(out_data)}개 항목)")


if __name__ == "__main__":
    main()
