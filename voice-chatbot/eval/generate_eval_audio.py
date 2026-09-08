"""
4개 언어(한/영/일/중) QA 질문을 LLM으로 paraphrase한 뒤 TTS로 음성(wav)을 합성해
저장한다. evaluate.py(타이핑 경로, STT/TTS 제외)와 같은 평가 방식을 실제 음성
파이프라인(STT 포함)에도 그대로 적용할 수 있도록 질문 음성 + 정답 매핑을 미리
준비해두는 것이 목적이다.

사용법: python generate_eval_audio.py
결과: eval_audio/<lang>/<id>.wav 전체와 eval_audio/manifest.json
"""

import json
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

ROOT = os.path.dirname(os.path.abspath(__file__))          # voice-chatbot/eval (평가 결과 저장 위치)
APP_ROOT = os.path.dirname(ROOT)                            # voice-chatbot (앱 코드/데이터 위치)
sys.path.insert(0, APP_ROOT)
load_dotenv(os.path.join(APP_ROOT, ".env"))

from evaluate import RAG_PATHS, load_entries, paraphrase_questions  # noqa: E402

TASKS = {
    "newblanc_intro", "newblanc_hotel_info", "newblanc_location",
    "newblanc_room", "newblanc_facility",
}
OUT_ROOT = os.path.join(ROOT, "eval_audio")

# 언어별 TTS 모델/목소리. 중국어는 tts-1의 6개 목소리 전부 어색하다고 확인돼
# 더 최신 모델(gpt-4o-mini-tts)로 바꿨고, 나머지는 tts-1 중 무작위로 하나씩 골랐다.
LANG_TTS = {
    "ko": {"model": "tts-1", "voice": "onyx"},
    "en": {"model": "tts-1", "voice": "alloy"},
    "ja": {"model": "tts-1", "voice": "onyx"},
    "zh": {"model": "gpt-4o-mini-tts", "voice": "alloy"},
}


def synth_wav(client: OpenAI, text: str, lang: str) -> bytes:
    cfg = LANG_TTS[lang]
    resp = client.audio.speech.create(model=cfg["model"], voice=cfg["voice"], input=text, response_format="wav")
    return resp.content


def main():
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    manifest = []

    for lang, path in RAG_PATHS.items():
        entries = load_entries(path, TASKS)
        print(f"[{lang}] {len(entries)}문항 paraphrase 생성 중...")
        paraphrases = paraphrase_questions(client, [e["question"] for e in entries], lang)

        lang_dir = os.path.join(OUT_ROOT, lang)
        os.makedirs(lang_dir, exist_ok=True)

        for i, (entry, pq) in enumerate(zip(entries, paraphrases)):
            wav_bytes = synth_wav(client, pq, lang)
            fname = f"{entry['id']}.wav"
            out_path = os.path.join(lang_dir, fname)
            with open(out_path, "wb") as f:
                f.write(wav_bytes)
            manifest.append({
                "lang": lang, "id": entry["id"], "task": entry["task"],
                "original_question": entry["question"], "paraphrase": pq,
                "reference_answer": entry["answer"],
                "wav_path": os.path.relpath(out_path, ROOT),
                "tts_model": LANG_TTS[lang]["model"], "tts_voice": LANG_TTS[lang]["voice"],
            })
            print(f"  [{lang} {i+1}/{len(entries)}] {fname}: {pq}")

    manifest_path = os.path.join(OUT_ROOT, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n총 {len(manifest)}개 음성 파일 생성 완료. manifest: {manifest_path}")


if __name__ == "__main__":
    main()
