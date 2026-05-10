"""claude_tracker.py — Anthropic Claude API adapter (Solar LLM 개발/테스트 대체용)

UpstageTracker와 동일한 인터페이스를 제공합니다.
UPSTAGE_API_KEY 없이 로컬 테스트 시 사용하세요.

사용법:
    from claude_tracker import ClaudeTracker
    tracker = ClaudeTracker()   # ANTHROPIC_API_KEY 환경변수 자동 로드
"""

import os
import time

try:
    import anthropic as _anthropic
except ImportError:
    raise ImportError("anthropic SDK가 필요합니다: pip install anthropic")

import pandas as pd

DEFAULT_MODEL = "claude-haiku-4-5-20251001"


class ClaudeTracker:
    """UpstageTracker 인터페이스 호환 — Anthropic Claude API 사용."""

    def __init__(self, api_key: str = None, model: str = DEFAULT_MODEL):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.model = model
        self.records: list[dict] = []
        self._client = None

        if not self.api_key:
            print(
                "[ClaudeTracker] 경고: ANTHROPIC_API_KEY 환경변수가 설정되지 않았습니다.\n"
                "  .env 파일에 ANTHROPIC_API_KEY=<key> 를 추가하거나\n"
                "  ClaudeTracker(api_key='...') 로 전달하세요."
            )

    def _get_client(self) -> "_anthropic.Anthropic":
        if self._client is None:
            self._client = _anthropic.Anthropic(api_key=self.api_key)
        return self._client

    def chat(
        self,
        question_id: str,
        messages: list[dict],
        token: str,
        model: str = None,
        system_prompt: str = None,
        **kwargs,
    ) -> str:
        """Claude API를 호출하고 결과를 기록합니다.

        Args:
            question_id:   쿼리 ID (예: "Q_001")
            messages:      [{"role": "user", "content": "..."}] 형식
            token:         무결성 검증 토큰 (기록용, API에 전달 안 됨)
            model:         모델 오버라이드
            system_prompt: 시스템 지시 문자열
            **kwargs:      temperature, max_tokens 등
        """
        client = self._get_client()

        temperature = float(kwargs.pop("temperature", 0))
        max_tokens = int(kwargs.pop("max_tokens", 256))

        create_kwargs: dict = dict(
            model=model or self.model,
            max_tokens=max_tokens,
            messages=messages,
            temperature=temperature,
        )
        if system_prompt:
            create_kwargs["system"] = system_prompt

        start = time.perf_counter()
        response = client.messages.create(**create_kwargs)
        elapsed = time.perf_counter() - start

        answer = response.content[0].text
        used_tokens = response.usage.input_tokens + response.usage.output_tokens

        self.records.append({
            "question_id":    question_id,
            "answer":         answer,
            "used_tokens":    used_tokens,
            "inference_time": round(elapsed, 3),
            "token":          token,
        })

        return answer

    def save_csv(self, path: str = "submission.csv") -> None:
        """기록된 결과를 CSV로 저장합니다."""
        if not self.records:
            print("[ClaudeTracker] 저장할 기록이 없습니다.")
            return

        df = pd.DataFrame(self.records)[
            ["question_id", "answer", "used_tokens", "inference_time", "token"]
        ]
        df.to_csv(path, index=False, encoding="utf-8")

        median_time = df["inference_time"].median()
        total_tok = df["used_tokens"].sum()
        print(
            f"[ClaudeTracker] {path} 저장 완료\n"
            f"  기록 수: {len(df)}개 | 중간값 응답: {median_time:.2f}초 | 총 토큰: {total_tok:,}"
        )
