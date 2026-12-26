"""Reranker 재정렬 (3단계): 후보 K개를 질문과 한 쌍씩 읽혀 다시 순위를 매긴다.

python -m rag.reranker "더위나 추위가 심하면 작업을 멈출 수 있나요?" -k 20 -n 5
python -m rag.reranker "…" --instruction regulation

- 모델: Qwen3-Reranker-0.6B. 점수를 바로 내는 분류 모델이 아니라 "yes"/"no"로만 답하도록
  지시받은 언어 모델이다. 마지막 위치의 yes/no 확률만 비교해 점수 = P(yes) / (P(yes) + P(no)).
- 입력 형식은 모델 카드의 공식 형식을 그대로 쓴다(시스템 문장, <Instruct>/<Query>/<Document>, 빈 <think>).
- 지시문은 1단계(질문 임베딩)에서 쓴 것을 그대로 쓴다. 문서 입력은 청크의 embedding_text.
- 입력을 몰래 자르지 않는다. 모델 한도를 넘으면 오류로 멈춘다(임베딩의 truncate: false와 같은 원칙).
- 기준값으로 걸러내지 않는다. K개 전체의 점수와 순위를 돌려주고 상위 N개를 다음 단계로 넘긴다.
"""
from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import psycopg

from rag.embedder import ollama_embedder, ollama_model_info
from rag.loader import DEFAULT_DSN
from rag.retriever import (DEFAULT_INSTRUCTION, INSTRUCTIONS, Candidate, SearchResult, candidate_label,
                       fit, resolve_instruction, retrieve)

if TYPE_CHECKING:  # torch·transformers는 모델을 실제로 쓸 때만 불러온다(테스트가 가벼워지도록)
    import torch

MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
# 입력을 만드는 규칙이 바뀌면 올린다. retriever.QUERY_FORMAT과 같은 역할.
RERANK_FORMAT = "qwen3-reranker:v1"
MAX_LENGTH = 8192  # 모델 카드 예시의 최대 길이

# 지시문이 없을 때(--instruction none) 모델 카드의 기본 지시문을 쓴다. 입력 형식에 지시문 칸이 있기 때문.
DEFAULT_RERANK_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
          "and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
          "<|im_start|>user\n")
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def build_rerank_content(instruction: str | None, query: str, document: str) -> str:
    """PREFIX와 SUFFIX 사이에 들어가는 사용자 입력. 공식 예시처럼 따로 토큰화해 이어 붙인다."""
    query = query.strip()
    if not query:
        raise ValueError("빈 질문입니다")
    return (f"<Instruct>: {instruction or DEFAULT_RERANK_INSTRUCTION}\n"
            f"<Query>: {query}\n<Document>: {document}")


class Reranker(Protocol):
    """점수 매기는 쪽. 테스트에서는 가짜를, 나중에는 다른 모델을 끼울 수 있게 형태만 정한다."""
    name: str
    revision: str

    def score(self, instruction: str | None, query: str, documents: list[str]) -> list[float]:
        """문서마다 0~1 점수. 순서는 documents와 같다."""
        ...


def default_device() -> str:
    """GPU를 쓸 수 있으면 cuda, 아니면 cpu."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


class QwenReranker:
    """transformers로 Qwen3-Reranker를 float32로 돌린다. 장치는 기본적으로 GPU가 있으면 GPU.

    후보 20개(약 5,900토큰) 측정:
    - CPU 배치 1 12.8초, 배치 8 18.3초. 계산량이 병목이라 묶으면 패딩만큼 느려진다.
    - GPU(RTX 4060 Ti) 배치 1 0.83초(최대 2.4GB), 배치 20 1.42초(5.0GB). 점수는 CPU와 1e-7 이내로 같다.
    - GPU float16은 0.64초지만 점수가 최대 4e-4 달라져 float32를 쓴다.
    그래서 batch_size 기본값은 1.
    """

    def __init__(self, model_name: str = MODEL_NAME, revision: str | None = None,
                 batch_size: int = 1, max_length: int = MAX_LENGTH, device: str | None = None) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if batch_size < 1:
            raise ValueError("batch_size는 1 이상이어야 합니다")
        started = time.perf_counter()
        try:  # 이미 받은 모델이면 네트워크에 묻지 않는다
            path = snapshot_download(model_name, revision=revision, local_files_only=True)
        except Exception:  # 캐시에 없을 때만 내려받는다(huggingface_hub 버전마다 예외 종류가 다르다)
            path = snapshot_download(model_name, revision=revision)
        self.name = model_name
        self.revision = path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]  # 스냅숏 폴더 이름 = 커밋 해시
        device = device or default_device()
        self.batch_size, self.max_length, self.device = batch_size, max_length, device

        self.tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(device).eval()
        self.yes_id = self._single_token("yes")
        self.no_id = self._single_token("no")
        self.prefix_ids: list[int] = self.tokenizer.encode(PREFIX, add_special_tokens=False)
        self.suffix_ids: list[int] = self.tokenizer.encode(SUFFIX, add_special_tokens=False)
        self.load_seconds = round(time.perf_counter() - started, 3)

    def _single_token(self, word: str) -> int:
        token_id = self.tokenizer.convert_tokens_to_ids(word)
        if token_id is None or token_id == self.tokenizer.unk_token_id:
            raise ValueError(f"토크나이저에 '{word}' 토큰이 없습니다. Qwen3-Reranker 계열 모델인지 확인하세요.")
        return token_id

    def encode(self, instruction: str | None, query: str, documents: list[str]) -> list[list[int]]:
        """문서마다 PREFIX + 입력 + SUFFIX 토큰. 한도를 넘으면 자르지 않고 ValueError."""
        contents = [build_rerank_content(instruction, query, doc) for doc in documents]
        body_ids = self.tokenizer(contents, add_special_tokens=False)["input_ids"]
        sequences = [self.prefix_ids + ids + self.suffix_ids for ids in body_ids]
        for i, ids in enumerate(sequences):
            if len(ids) > self.max_length:
                raise ValueError(f"{i + 1}번째 문서 입력이 {len(ids)}토큰으로 한도 {self.max_length}를 넘습니다")
        return sequences

    def score(self, instruction: str | None, query: str, documents: list[str]) -> list[float]:
        import torch

        scores: list[float] = []
        sequences = self.encode(instruction, query, documents)
        for start in range(0, len(sequences), self.batch_size):
            batch = self.tokenizer.pad({"input_ids": sequences[start:start + self.batch_size]},
                                       padding=True, return_tensors="pt")
            scores.extend(self._score_batch(batch["input_ids"], batch["attention_mask"]))
        return scores

    def _score_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> list[float]:
        import torch

        with torch.no_grad():
            # logits_to_keep=1: 마지막 위치의 로짓만 만든다. 전체 위치 × 어휘 15만 개를 만들면
            # 배치 8 × 600토큰에서 약 3GB가 들기 때문. 왼쪽 패딩이라 마지막 위치는 항상 실제 토큰이다.
            logits = self.model(input_ids=input_ids.to(self.device),
                                attention_mask=attention_mask.to(self.device),
                                logits_to_keep=1).logits[:, -1, :]
        pair = torch.stack([logits[:, self.no_id], logits[:, self.yes_id]], dim=1).float()
        return torch.softmax(pair, dim=1)[:, 1].tolist()


# ---------------------------------------------------------------- 재정렬

@dataclass(frozen=True)
class RerankedCandidate:
    candidate: Candidate            # 2단계 결과(임베딩 순위 candidate.rank, 유사도 포함)
    score: float                    # Reranker 점수 0~1
    rank: int                       # Reranker 순위, 1부터


@dataclass(frozen=True)
class RerankResult:
    search: SearchResult            # 1·2단계 결과
    ranked: list[RerankedCandidate]  # K개 전체, 새 순서
    top_n: int
    model: str
    revision: str                   # Hugging Face 커밋 해시(모델 파일이 바뀌면 점수가 달라질 수 있다)
    instruction: str                # 실제로 넣은 지시문
    seconds: float
    rerank_format: str = RERANK_FORMAT

    @property
    def top(self) -> list[RerankedCandidate]:
        """근거 구성(4단계)에 넘길 상위 N개."""
        return self.ranked[:self.top_n]


def check_scores(scores: list[float], expected: int) -> None:
    if len(scores) != expected:
        raise ValueError(f"점수 수가 후보 수와 다릅니다: {len(scores)} != {expected}")
    for i, s in enumerate(scores, 1):
        if not math.isfinite(s) or not 0.0 <= s <= 1.0:
            raise ValueError(f"{i}번째 점수가 0~1 범위가 아닙니다: {s}")


def rerank(search: SearchResult, reranker: Reranker, top_n: int = 5,
           instruction: str | None = None) -> RerankResult:
    """후보를 Reranker 점수 순으로 다시 세운다. 점수가 같으면 임베딩 순위를 따른다.

    instruction을 주지 않으면 1단계 질문 임베딩에 쓴 지시문을 그대로 쓴다.
    """
    if top_n < 1:
        raise ValueError("top_n은 1 이상이어야 합니다")
    instruction = instruction or search.query.instruction or DEFAULT_RERANK_INSTRUCTION
    candidates = search.candidates
    started = time.perf_counter()
    scores = reranker.score(instruction, search.query.question, [c.embedding_text for c in candidates])
    seconds = round(time.perf_counter() - started, 3)
    check_scores(scores, len(candidates))
    order = sorted(zip(scores, candidates), key=lambda pair: (-pair[0], pair[1].rank))
    ranked = [RerankedCandidate(c, round(s, 6), i) for i, (s, c) in enumerate(order, 1)]
    return RerankResult(search, ranked, top_n, reranker.name, reranker.revision, instruction, seconds)


# ---------------------------------------------------------------- 출력

def print_result(result: RerankResult, load_seconds: float | None = None) -> None:
    print(f"지시문: {result.instruction}\n")
    print("순위  점수    임베딩순위(유사도)  위치                          본문")
    for r in result.ranked:
        c = r.candidate
        moved = c.rank - r.rank
        arrow = f"▲{moved}" if moved > 0 else f"▼{-moved}" if moved < 0 else " -"
        body = " ".join(c.text.split())
        print(f"{r.rank:>4}  {r.score:.3f}  {c.rank:>3} ({c.similarity:.3f}) {fit(arrow, 4)} "
              f"{fit(candidate_label(c), 28)} {fit(body, 50)}")
        if r.rank == result.top_n and r.rank < len(result.ranked):
            print(f"{'-' * 20} 위 {result.top_n}개를 근거 구성에 넘긴다 {'-' * 20}")
    query = result.search.query
    timing = f"임베딩 {query.seconds}초, 검색 {result.search.seconds}초, 재정렬 {result.seconds}초"
    if load_seconds is not None:
        timing += f", 모델 로드 {load_seconds}초"
    print(f"\n{result.model}@{result.revision[:12]}  {timing}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("-k", type=int, default=20, help="후보 수 (기본 20)")
    parser.add_argument("-n", "--top-n", type=int, default=5, help="근거 구성에 넘길 수 (기본 5)")
    parser.add_argument("--instruction", choices=list(INSTRUCTIONS), default=DEFAULT_INSTRUCTION,
                        help="질문 임베딩과 Reranker에 함께 쓸 지시문 (기본: general)")
    parser.add_argument("--instruction-text", help="지시문을 직접 지정 (--instruction 대신 쓴다)")
    parser.add_argument("--model", default="qwen3-embedding:0.6b", help="질문 임베딩 모델")
    parser.add_argument("--reranker", default=MODEL_NAME, help="Reranker 모델 (Hugging Face 이름)")
    parser.add_argument("--batch-size", type=int, default=1, help="한 번에 넣는 후보 수 (기본 1)")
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
        reranker = QwenReranker(args.reranker, batch_size=args.batch_size, device=args.device)
        result = rerank(found, reranker, args.top_n)
    except (OSError, ValueError, psycopg.Error) as error:
        raise SystemExit(f"재정렬 실패: {error}")
    print_result(result, reranker.load_seconds)


if __name__ == "__main__":
    main()
