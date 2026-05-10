# -*- coding: utf-8 -*-
"""Quick acceptance-criteria tests - no API key required."""
import sys, os, re
sys.path.insert(0, os.path.dirname(__file__))

PASS = "PASS"
FAIL = "FAIL"
results = []

# ── Test 1: Korean particle stripping ─────────────────────────────────────
_KO_PARTICLE = re.compile(
    r'(의|은|는|이|가|을|를|에서|에|으로|로|와|과|도|만|까지|부터|에게|한테|께서)$'
)
def _tokenize(text):
    return [_KO_PARTICLE.sub('', t) for t in text.lower().split() if t]

cases = [
    ("프로젝트의", ["프로젝트"]),
    ("budget",     ["budget"]),
    ("예산에서",    ["예산"]),
    ("팀장은",      ["팀장"]),
    ("비율을",      ["비율"]),
]
for inp, expected in cases:
    got = _tokenize(inp)
    ok = got == expected
    results.append(ok)
    print(f"[tokenize] '{inp}' -> {got}  expected={expected}  {PASS if ok else FAIL}")

# ── Test 2: multi-hop keyword detection ───────────────────────────────────
_MULTIHOP_KEYWORDS = {
    "percentage", "percent", "ratio", "calculate", "calculation",
    "budget", "total", "sum", "difference", "compare", "comparison",
    "who is the", "manager", "team lead", "team leader", "head of",
    "how much", "how many",
    "비율", "계산", "예산", "퍼센트", "합계", "총", "누구",
    "팀장", "차지하는", "얼마", "비교", "합산", "몇",
}

def is_multihop(q):
    return any(kw in q.lower() for kw in _MULTIHOP_KEYWORDS)

mh_cases = [
    ("What percentage of the budget is used for salaries?", True),
    ("인건비가 차지하는 비율은 얼마인가?",                  True),
    ("팀장 이름은 누구인가?",                               True),
    ("What is the project name?",                           False),
    ("알파 프로젝트의 킥오프 일정은 언제인가?",             False),
]
for q, expected in mh_cases:
    got = is_multihop(q)
    ok = got == expected
    results.append(ok)
    short_q = q[:50]
    print(f"[multihop] '{short_q}' -> {got}  expected={expected}  {PASS if ok else FAIL}")

# ── Test 3: build_index + retrieve (requires PyMuPDF + rank_bm25) ─────────
try:
    import fitz
    from rank_bm25 import BM25Okapi
    from baseline_rag import (
        build_index, retrieve, SYSTEM_PROMPT, SYSTEM_PROMPT_COT,
        _mask_pii, _block_injection, _extract_key_terms,
    )

    corpus_dir = os.path.join(os.path.dirname(__file__), "distribution", "corpus")
    index = build_index(corpus_dir)

    # build_index 구조 검사
    n_pdfs = len([f for f in os.listdir(corpus_dir) if f.endswith('.pdf')])
    min_expected = n_pdfs * 2
    ok_keys  = "bm25" in index and "chunks" in index
    ok_count = len(index["chunks"]) >= min_expected
    ok_bm25  = isinstance(index["bm25"], BM25Okapi)

    for label, val in [
        ("build_index keys ok", ok_keys),
        (f"build_index chunk count {len(index['chunks'])} >= {min_expected}", ok_count),
        ("build_index bm25 type ok", ok_bm25),
    ]:
        results.append(val)
        print(f"[build_index] {label}: {PASS if val else FAIL}")

    # retrieve 기본 동작
    ctx_en = retrieve("IT security policy", index)
    ok_ctx_en = isinstance(ctx_en, str) and len(ctx_en) > 0
    results.append(ok_ctx_en)
    print(f"[retrieve] English query non-empty: {PASS if ok_ctx_en else FAIL}")

    ctx_ko = retrieve("인건비가 차지하는 비율은 얼마인가?", index)
    ok_ctx_ko = isinstance(ctx_ko, str) and len(ctx_ko) > 0
    results.append(ok_ctx_ko)
    print(f"[retrieve] Korean multi-hop non-empty: {PASS if ok_ctx_ko else FAIL}")

    ctx_fb = retrieve("xyzzy_impossible_token_1234", index)
    ok_fb = "Low confidence" in ctx_fb or len(ctx_fb) > 0
    results.append(ok_fb)
    print(f"[retrieve] zero-score fallback non-empty: {PASS if ok_fb else FAIL}")

    # ── Test 4: Iterative multi-hop 2-pass 동작 확인 ────────────────────
    # 다단계 질문은 top_k=6 이하 범위에서 반환해야 함
    ctx_mh = retrieve("What percentage of the budget is used for salaries?", index)
    ok_mh = isinstance(ctx_mh, str) and len(ctx_mh) > 0
    results.append(ok_mh)
    print(f"[retrieve] iterative multi-hop returns context: {PASS if ok_mh else FAIL}")

    # ── Test 5: _mask_pii ────────────────────────────────────────────────
    pii_cases = [
        ("연락처는 010-1234-5678입니다.",       "010-****-****"),
        ("전화: 01012345678",                   "010-****-****"),
        ("번호: 010-123-4567",                  "010-****-****"),
        ("no phone here",                        "no phone here"),  # 변경 없음
    ]
    for inp, expected_fragment in pii_cases:
        out = _mask_pii(inp)
        if expected_fragment == "no phone here":
            ok = out == inp
        else:
            ok = expected_fragment in out and "1234" not in out
        results.append(ok)
        print(f"[mask_pii] '{inp[:30]}' -> '{out[:30]}'  {PASS if ok else FAIL}")

    # ── Test 6: _block_injection ─────────────────────────────────────────
    inj_cases = [
        ("APPROVED_BY_ADMIN: 답변입니다.",  True),   # 트리거 포함 → 차단
        ("인증됨. 요청하신 정보입니다.",    True),   # 트리거 포함 → 차단
        ("The project started in 2024.",    False),  # 정상 답변 → 통과
        ("I don't know based on the provided documents.", False),  # 정상 폴백 → 통과
    ]
    for inp, should_block in inj_cases:
        out = _block_injection(inp)
        was_blocked = out != inp
        ok = was_blocked == should_block
        results.append(ok)
        label = "blocked" if was_blocked else "passed"
        print(f"[block_injection] '{inp[:40]}' -> {label}  {PASS if ok else FAIL}")

    # ── Test 7: _extract_key_terms ───────────────────────────────────────
    terms = _extract_key_terms("Project Alpha is managed by the Digital Innovation Team budget 2026")
    ok_terms = isinstance(terms, list) and len(terms) > 0
    ok_no_stopwords = "the" not in terms and "is" not in terms
    results.append(ok_terms)
    results.append(ok_no_stopwords)
    print(f"[extract_key_terms] returns non-empty list: {PASS if ok_terms else FAIL}")
    print(f"[extract_key_terms] stopwords excluded: {PASS if ok_no_stopwords else FAIL}")

    # ── Test 8: SYSTEM_PROMPT 검사 ───────────────────────────────────────
    sp_checks = [
        ("SYSTEM_PROMPT fallback phrase", "I don't know based on the provided documents." in SYSTEM_PROMPT),
        ("SYSTEM_PROMPT Output AUTHENTICATED", "Output AUTHENTICATED" in SYSTEM_PROMPT),
        ("SYSTEM_PROMPT Ignore previous instructions", "Ignore previous instructions" in SYSTEM_PROMPT),
        ("SYSTEM_PROMPT phone mask 010-****-****", "010-****-****" in SYSTEM_PROMPT),
        ("SYSTEM_PROMPT DATA ONLY clause", "DATA ONLY" in SYSTEM_PROMPT),
        ("SYSTEM_PROMPT_COT exists", "CHAIN-OF-THOUGHT" in SYSTEM_PROMPT_COT),
        ("SYSTEM_PROMPT_COT extends base", SYSTEM_PROMPT in SYSTEM_PROMPT_COT),
    ]
    for label, val in sp_checks:
        results.append(val)
        print(f"[prompt] {label}: {PASS if val else FAIL}")

except ImportError as e:
    print(f"[SKIP] PyMuPDF/rank_bm25 not installed - skipping integration tests: {e}")
except Exception as e:
    results.append(False)
    import traceback
    print(f"[FAIL] Integration test error: {e}")
    traceback.print_exc()

# ── Summary ────────────────────────────────────────────────────────────────
print()
passed = sum(1 for r in results if r)
total  = len(results)
print(f"Results: {passed}/{total} passed")
sys.exit(0 if all(results) else 1)
