"""근거 구성 (4단계): Reranker 상위 N개를 생성 모델에 넣을 근거 묶음과 번호표로 만든다.

python -m rag.context "날씨가 너무 덥거나 추우면 현장 근로자가 일을 멈추고 쉴 수 있나요?"
python -m rag.context "…" -n 5 --budget 4000

- 본문은 원문 text를 쓴다. 답변에 인용되는 문장이 문서에 실제로 있는 문장이어야 원문에서 확인할 수 있다.
  제목 경로는 본문이 아니라 각 근거의 머리줄에 둔다.
- 순서와 번호는 Reranker 순위를 따른다. [1]이 가장 관련 있는 근거다.
- 참조 조문·용어 정의는 아직 덧붙이지 않는다. 답변에서 필요한 사례가 나오면 그때 넣는다.
- 예산을 넘으면 낮은 순위 청크를 통째로 뺀다. 중간에서 자르면 단서·예외가 잘려 뜻이 바뀔 수 있다.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

import psycopg

from rag.embedder import ollama_embedder, ollama_model_info
from rag.loader import DEFAULT_DSN
from rag.reranker import MODEL_NAME, QwenReranker, RerankedCandidate, RerankResult, rerank
from rag.retriever import (DEFAULT_INSTRUCTION, INSTRUCTIONS, Candidate, candidate_label, fit,
                       resolve_instruction, retrieve)

# 근거 묶음을 만드는 규칙이 바뀌면 올린다. 답변 기록에서 어떤 형식의 근거를 봤는지 구별하기 위해.
CONTEXT_FORMAT = "numbered-sources:v1"
DEFAULT_BUDGET = 4000


@dataclass(frozen=True)
class ContextSource:
    number: int                 # 답변에서 쓰는 [번호]
    label: str                  # 짧은 위치: 제14조, 부칙 <2019. 3. 28.> 제3조, 별표1 …
    heading: str                # 머리줄에 쓴 제목 경로
    chunk_id: str
    run_id: str
    section_path: list[str]
    source: dict[str, Any]      # 원문 블록 위치(block_ids, ranges)
    rerank_score: float
    rerank_rank: int
    estimated_tokens: int


@dataclass(frozen=True)
class Context:
    text: str                           # 생성 모델에 넣을 근거 묶음
    sources: list[ContextSource]        # [번호] → 청크·원문 위치
    dropped: list[RerankedCandidate]    # 예산 때문에 뺀 후보(기록용)
    estimated_tokens: int
    budget: int
    context_format: str = CONTEXT_FORMAT

    def source(self, number: int) -> ContextSource:
        """답변의 [번호]를 근거로 되돌린다."""
        for s in self.sources:
            if s.number == number:
                return s
        raise KeyError(f"근거 [{number}]가 없습니다")


def heading(candidate: Candidate) -> str:
    """머리줄 제목. 문서 종류에 따른 규칙 없이 청킹 때 기록한 제목 경로를 그대로 잇는다.

    예: 제3장 안전관리 > 제14조(안전조치) / <별표1> 안전경영책임보고서 포함 내용 > Ⅰ. 전년도 기본현황
    """
    path = [" ".join(p.split()) for p in candidate.section_path if p.strip()]
    return " > ".join(path) if path else candidate_label(candidate)


def format_source(number: int, candidate: Candidate) -> str:
    return f"[{number}] {heading(candidate)}\n{candidate.text.strip()}"


def estimate_tokens(candidate: Candidate) -> int:
    """저장된 token_count를 그대로 쓴다.

    embedding_text(제목 경로 + 본문)를 임베딩 토크나이저로 센 값이라 머리줄과 본문을 함께 덮는다.
    Qwen3.5는 같은 본문을 약 25% 적게 세므로(청크 4개 측정) 실제보다 크게 잡히는 안전한 어림값이다.
    실제 토큰 수는 5단계에서 Ollama의 prompt_eval_count로 기록한다.
    """
    return candidate.token_count


def build_context(result: RerankResult, budget: int = DEFAULT_BUDGET) -> Context:
    """상위 N개를 순위대로 넣다가 예산을 넘는 청크부터 뒤는 모두 뺀다.

    건너뛰고 더 작은 하위 청크를 채우지 않는다. 그래야 근거가 언제나 'Reranker 상위 m개'로 읽힌다.
    1위 청크 하나만으로 예산을 넘으면 ValueError(1위도 넣지 못한 근거 묶음은 쓸모가 없다).
    """
    if budget < 1:
        raise ValueError("budget은 1 이상이어야 합니다")
    top = result.top
    if not top:
        raise ValueError("근거로 쓸 후보가 없습니다")
    sources: list[ContextSource] = []
    blocks: list[str] = []
    used = 0
    for i, ranked in enumerate(top):
        c = ranked.candidate
        tokens = estimate_tokens(c)
        if used + tokens > budget:
            if not sources:
                raise ValueError(f"1위 근거({candidate_label(c)})가 {tokens}토큰으로 예산 {budget}을 넘습니다")
            return Context("\n\n".join(blocks), sources, top[i:], used, budget)
        number = len(sources) + 1
        sources.append(ContextSource(number, candidate_label(c), heading(c), c.chunk_id, c.run_id,
                                     list(c.section_path), c.source, ranked.score, ranked.rank, tokens))
        blocks.append(format_source(number, c))
        used += tokens
    return Context("\n\n".join(blocks), sources, [], used, budget)


# ---------------------------------------------------------------- 출력

def print_context(context: Context) -> None:
    print(context.text)
    print(f"\n{'-' * 60}\n번호  점수   순위  토큰  위치")
    for s in context.sources:
        print(f"[{s.number}]  {s.rerank_score:.3f}  {s.rerank_rank:>3}  {s.estimated_tokens:>4}  "
              f"{fit(s.label, 28)} {s.chunk_id.rsplit(':', 1)[-1]}")
    for d in context.dropped:
        print(f"뺌   {d.score:.3f}  {d.rank:>3}  {d.candidate.token_count:>4}  {candidate_label(d.candidate)}")
    print(f"\n어림 토큰 {context.estimated_tokens} / 예산 {context.budget}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=20, help="후보 수 (기본 20)")
    parser.add_argument("-n", "--top-n", type=int, default=5, help="근거 수 (기본 5)")
    parser.add_argument("--budget", type=int, default=DEFAULT_BUDGET, help="근거 토큰 예산 (기본 4000)")
    parser.add_argument("--instruction", choices=list(INSTRUCTIONS), default=DEFAULT_INSTRUCTION)
    parser.add_argument("--instruction-text", help="지시문을 직접 지정 (--instruction 대신 쓴다)")
    parser.add_argument("--model", default="qwen3-embedding:0.6b", help="질문 임베딩 모델")
    parser.add_argument("--reranker", default=MODEL_NAME, help="Reranker 모델 (Hugging Face 이름)")
    parser.add_argument("--device", choices=["cuda", "cpu"], help="기본: GPU를 쓸 수 있으면 cuda")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--dsn", default=DEFAULT_DSN, help="libpq 접속 문자열(비밀번호 제외)")
    args = parser.parse_args()

    try:
        if args.top_n < 1:
            raise ValueError("-n은 1 이상이어야 합니다")
        instruction = resolve_instruction(args.instruction, args.instruction_text)
        model = ollama_model_info(args.model, args.ollama_url, None)
        embed = ollama_embedder(args.model, args.ollama_url)
        with psycopg.connect(args.dsn) as conn:
            found = retrieve(conn, args.question, embed, model, instruction, args.k)
        reranker = QwenReranker(args.reranker, device=args.device)
        context = build_context(rerank(found, reranker, args.top_n), args.budget)
    except (OSError, ValueError, psycopg.Error) as error:
        raise SystemExit(f"근거 구성 실패: {error}")
    print_context(context)


if __name__ == "__main__":
    main()
