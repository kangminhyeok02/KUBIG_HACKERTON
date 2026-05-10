"""test_e2e.py — 로컬 End-to-End 파이프라인 테스트 (Claude API 사용)

Solar API 키 없이 Claude API로 전체 RAG 파이프라인을 검증합니다.
더미 질문 5개를 실행하고 결과를 출력합니다.

실행:
    python test_e2e.py
"""

import os
import sys


def _load_env(path: str = ".env") -> None:
    """간단한 .env 파서 (python-dotenv 불필요)."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


_load_env()
sys.path.insert(0, os.path.dirname(__file__))

from openai_tracker import OpenAITracker          # noqa: E402
from decryptor import load_test_suite             # noqa: E402
from baseline_rag import build_index, retrieve, generate_answer  # noqa: E402

CORPUS_DIR = os.path.join(os.path.dirname(__file__), "distribution", "corpus")


def main() -> None:
    print("=" * 65)
    print("  End-to-End RAG Pipeline Test  (Claude API / dev mode)")
    print("=" * 65)

    # ── 1. BM25 인덱스 빌드 ─────────────────────────────────────────
    print("\n[1] Building BM25 index from corpus...")
    index = build_index(CORPUS_DIR)
    print(f"    chunks: {len(index['chunks'])}")

    # ── 2. 더미 질문 로드 ───────────────────────────────────────────
    print("\n[2] Loading test questions (dummy suite)...")
    questions = load_test_suite()
    print(f"    {len(questions)}개 질문 로드됨\n")

    # ── 3. 트래커 생성 ──────────────────────────────────────────────
    tracker = OpenAITracker()

    # ── 4. 질문별 파이프라인 실행 ────────────────────────────────────
    print("[3] Running pipeline...\n" + "-" * 65)

    for q in questions:
        qid      = q["question_id"]
        question = q["question"]
        token    = q["token"]

        context = retrieve(question, index)
        answer  = generate_answer(
            question    = question,
            context     = context,
            tracker     = tracker,
            question_id = qid,
            token       = token,
        )

        short_q = question[:70] + ("..." if len(question) > 70 else "")
        short_a = answer[:150]  + ("..." if len(answer) > 150 else "")
        print(f"[{qid}] {short_q}")
        print(f"  → {short_a}\n")

    # ── 5. 결과 요약 ────────────────────────────────────────────────
    print("-" * 65)
    print(f"\n[4] Summary: {len(tracker.records)} answers generated")
    total_tok = sum(r["used_tokens"] for r in tracker.records)
    for r in tracker.records:
        print(
            f"  {r['question_id']}: {r['used_tokens']:>5} tokens  "
            f"{r['inference_time']:.2f}s"
        )
    print(f"  {'TOTAL':>6}: {total_tok:>5} tokens")

    # ── 6. CSV 저장 ─────────────────────────────────────────────────
    print()
    tracker.save_csv("submission_test.csv")


if __name__ == "__main__":
    main()
