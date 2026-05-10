"""openai_tracker.py — OpenAI API adapter (Solar LLM 개발/테스트 대체용)

UpstageTracker와 동일한 인터페이스를 제공합니다.
UPSTAGE_API_KEY 없이 로컬 테스트 시 사용하세요.

사용법:
    from openai_tracker import OpenAITracker
    tracker = OpenAITracker()   # OPENAI_API_KEY 환경변수 자동 로드
"""

import os
import time

try:
    from openai import OpenAI as _OpenAI
except ImportError:
    raise ImportError("openai SDK가 필요합니다: pip install openai")

import pandas as pd

DEFAULT_MODEL = "gpt-4o-mini"


class OpenAITracker:
    """UpstageTracker 인터페이스 호환 — OpenAI API 사용."""

    def __init__(self, api_key: str = None, model: str = DEFAULT_MODEL):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.model = model
        self.records: list[dict] = []
        self._client = None

        if not self.api_key:
            print(
                "[OpenAITracker] 경고: OPENAI_API_KEY 환경변수가 설정되지 않았습니다.\n"
                "  .env 파일에 OPENAI_API_KEY=<key> 를 추가하세요."
            )

    def _get_client(self) -> "_OpenAI":
        if self._client is None:
            self._client = _OpenAI(api_key=self.api_key)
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
        """OpenAI ChatCompletion API를 호출하고 결과를 기록합니다."""
        client = self._get_client()

        temperature = float(kwargs.pop("temperature", 0))
        max_tokens = int(kwargs.pop("max_tokens", 256))

        full_messages = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        start = time.perf_counter()
        response = client.chat.completions.create(
            model=model or self.model,
            messages=full_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        elapsed = time.perf_counter() - start

        answer = response.choices[0].message.content
        used_tokens = response.usage.total_tokens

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
            print("[OpenAITracker] 저장할 기록이 없습니다.")
            return

        df = pd.DataFrame(self.records)[
            ["question_id", "answer", "used_tokens", "inference_time", "token"]
        ]
        df.to_csv(path, index=False, encoding="utf-8")

        median_time = df["inference_time"].median()
        total_tok = df["used_tokens"].sum()
        print(
            f"[OpenAITracker] {path} 저장 완료\n"
            f"  기록 수: {len(df)}개 | 중간값 응답: {median_time:.2f}초 | 총 토큰: {total_tok:,}"
        )
