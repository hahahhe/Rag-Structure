"""답변 생성 (5·6단계): 근거 묶음과 질문을 Qwen3.5에 넘겨 [번호]가 붙은 답변을 받고 인용을 확인한다.

python -m rag.answer "날씨가 너무 덥거나 추우면 현장 근로자가 일을 멈추고 쉴 수 있나요?"
python -m rag.answer "…" --show-context        # 근거 묶음도 출력
python -m rag.answer "…" --no-save             # 실행 기록을 남기지 않음

- thinking은 끈다(think: false). 같은 근거에는 같은 답이 나오도록 temperature 0, seed 0으로 고정한다.
- 근거에 답이 없으면 고정 문구 NO_ANSWER로 답하게 해서 코드로 가려낸다.
- 입력을 몰래 자르지 않는다. Ollama는 num_ctx를 넘는 입력을 오류 없이 잘라 내므로 호출 전후로 막는다.
- 인용은 번호가 실제 근거를 가리키는지만 확인한다. 답변 내용이 근거와 맞는지는 사람이 본다.
- 질문마다 data/answers/answers.jsonl에 한 줄씩 기록한다.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import psycopg

from rag.context import CONTEXT_FORMAT, DEFAULT_BUDGET, Context, build_context
from rag.embedder import (INPUT_FORMAT, EmbedFn, ModelInfo, _request, input_hash, ollama_embedder,
                      ollama_model_info)
from rag.loader import DEFAULT_DSN
from rag.reranker import MODEL_NAME, RERANK_FORMAT, QwenReranker, Reranker, RerankResult, rerank
from rag.retriever import (DEFAULT_INSTRUCTION, INSTRUCTIONS, QUERY_FORMAT, candidate_label,
                       resolve_instruction, retrieve)

DEFAULT_GENERATOR = "qwen3.5:9b-q4_K_M"
DEFAULT_OUTPUT = Path("data/answers/answers.jsonl")
# 프롬프트 문장이나 구성이 바뀌면 올린다. 기록에서 어떤 프롬프트로 만든 답인지 구별하기 위해.
PROMPT_FORMAT = "grounded-ko:v1"

NO_ANSWER = "제공된 근거에서 답을 찾을 수 없습니다."
SYSTEM_PROMPT = f"""다음 규칙에 따라 제공된 근거 문서만으로 질문에 답합니다.
- 근거에 있는 내용만으로 답한다. 근거에 없는 사실을 추측하거나 보태지 않는다.
- 내용을 쓴 문장 끝에 그 내용이 나온 근거 번호를 [1]처럼 붙인다. 여러 개면 [1][3].
- 근거에 답이 없으면 정확히 "{NO_ANSWER}"라고만 답한다.
- 한국어로 간결하게 답한다."""

DEFAULT_OPTIONS: dict[str, Any] = {
    "temperature": 0,        # 모델 기본값 1. 같은 근거에 같은 답이 나와야 실행을 비교할 수 있다
    "presence_penalty": 0,   # 모델 기본값 1.5. 조문의 반복 표현을 옮길 때 방해가 된다
    "seed": 0,
    "num_ctx": 8192,         # 규칙 + 근거(최대 4,000) + 질문 + 답변(최대 1,024)
    "num_predict": 1024,     # 반복하며 끝나지 않는 답을 막는 상한
}
# 근거 밖의 입력(규칙 문장, 채팅 형식 토큰, '근거:'·'질문:') 어림값. 규칙 문장은 약 150토큰이다.
PROMPT_OVERHEAD = 300


# ---------------------------------------------------------------- 프롬프트와 호출

def build_messages(question: str, context: Context) -> list[dict[str, str]]:
    """근거를 먼저, 질문을 뒤에 둔다."""
    question = question.strip()
    if not question:
        raise ValueError("빈 질문입니다")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"근거:\n{context.text}\n\n질문: {question}"}]


def prompt_hash(messages: list[dict[str, str]]) -> str:
    return input_hash(json.dumps(messages, ensure_ascii=False, sort_keys=True))


def check_prompt_budget(context: Context, question: str, options: dict[str, Any]) -> int:
    """호출 전 확인. 입력 어림값이 num_ctx - num_predict를 넘으면 ValueError. 어림값을 돌려준다.

    질문은 글자 수를 토큰 수로 친다(한국어는 대개 글자보다 토큰이 적어 크게 잡힌다).
    """
    estimated = context.estimated_tokens + PROMPT_OVERHEAD + len(question)
    limit = options["num_ctx"] - options["num_predict"]
    if estimated > limit:
        raise ValueError(f"입력 어림값 {estimated}토큰이 한도 {limit}(num_ctx - num_predict)를 넘습니다. "
                         f"--budget을 줄이거나 num_ctx를 늘리세요.")
    return estimated


@dataclass(frozen=True)
class ChatResult:
    content: str
    thinking: str               # think: false면 비어 있어야 한다
    prompt_tokens: int          # Ollama prompt_eval_count
    output_tokens: int          # Ollama eval_count
    done_reason: str            # stop | length …
    seconds: float


ChatFn = Callable[[list[dict[str, str]], dict[str, Any]], ChatResult]


@dataclass(frozen=True)
class ChatModel:
    name: str
    digest: str
    ollama_version: str | None


def ollama_chat_model(model: str, url: str) -> ChatModel:
    tags = _request(url, "/api/tags")["models"]
    digest = next((m["digest"] for m in tags if m["name"] == model or m["model"] == model), None)
    if digest is None:
        raise ValueError(f"Ollama에 모델이 없습니다: {model}")
    return ChatModel(model, digest, _request(url, "/api/version").get("version"))


def ollama_chat(model: str, url: str, keep_alive: str = "5m") -> ChatFn:
    """/api/chat 한 번 호출. 생성은 비싸므로 다시 시도하지 않는다."""
    def chat(messages: list[dict[str, str]], options: dict[str, Any]) -> ChatResult:
        payload = {"model": model, "messages": messages, "stream": False, "think": False,
                   "keep_alive": keep_alive, "options": options}
        started = time.perf_counter()
        try:
            body = _request(url, "/api/chat", payload, timeout=600)
        except urllib.error.HTTPError as error:
            raise ValueError(f"Ollama 생성 실패 {error.code}: {error.read().decode(errors='replace')}") from error
        message = body.get("message") or {}
        return ChatResult(message.get("content", ""), message.get("thinking") or "",
                          int(body.get("prompt_eval_count", 0)), int(body.get("eval_count", 0)),
                          body.get("done_reason", ""), round(time.perf_counter() - started, 3))
    return chat


# ---------------------------------------------------------------- 인용 확인

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1], [1][3], [1, 3]


@dataclass(frozen=True)
class Citations:
    cited: list[int]            # 실제 근거를 가리키는 번호, 처음 나온 순서
    invalid: list[int]          # 근거에 없는 번호
    no_answer: bool             # 고정 문구로 답했는가


def check_citations(answer: str, context: Context) -> Citations:
    if answer.strip() == NO_ANSWER:
        return Citations([], [], True)
    valid = {s.number for s in context.sources}
    numbers = [int(n) for group in CITATION.findall(answer) for n in group.split(",")]
    unique = list(dict.fromkeys(numbers))
    return Citations([n for n in unique if n in valid], [n for n in unique if n not in valid], False)


def answer_warnings(chat: ChatResult, citations: Citations, options: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    if chat.done_reason == "length":
        warnings.append(f"출력 상한({options['num_predict']}토큰)에 걸려 답변이 잘렸을 수 있습니다")
    if chat.thinking:
        warnings.append(f"think: false인데 생각 출력이 {len(chat.thinking)}자 나왔습니다")
    if not chat.content.strip():
        warnings.append("빈 답변입니다")
    elif citations.invalid:
        warnings.append(f"근거에 없는 번호를 인용했습니다: {citations.invalid}")
    elif not citations.no_answer and not citations.cited:
        warnings.append("인용 번호가 없습니다")
    return warnings


# ---------------------------------------------------------------- 답변

@dataclass(frozen=True)
class Answer:
    question: str
    context: Context
    model: ChatModel
    options: dict[str, Any]
    messages: list[dict[str, str]]
    chat: ChatResult
    citations: Citations
    estimated_prompt_tokens: int
    warnings: list[str] = field(default_factory=list)
    prompt_format: str = PROMPT_FORMAT


def generate_answer(question: str, context: Context, chat: ChatFn, model: ChatModel,
                    options: dict[str, Any] | None = None) -> Answer:
    options = {**DEFAULT_OPTIONS, **(options or {})}
    estimated = check_prompt_budget(context, question, options)
    messages = build_messages(question, context)
    result = chat(messages, options)
    # 호출 후 확인: 실제 입력이 한도에 닿았으면 Ollama가 앞부분을 잘랐을 수 있다
    if result.prompt_tokens >= options["num_ctx"] - options["num_predict"]:
        raise ValueError(f"실제 입력 {result.prompt_tokens}토큰이 한도에 닿아 근거가 잘렸을 수 있습니다")
    citations = check_citations(result.content, context)
    return Answer(question.strip(), context, model, options, messages, result, citations, estimated,
                  answer_warnings(result, citations, options))


def answer_question(question: str, *, dsn: str, embed: EmbedFn, embed_model: ModelInfo, reranker: Reranker,
                    chat: ChatFn, generator: ChatModel, instruction: str | None, k: int = 20, top_n: int = 5,
                    budget: int = DEFAULT_BUDGET,
                    document_ids: Sequence[str] | None = None) -> tuple[Answer, RerankResult]:
    """검색 → 재정렬 → 근거 구성 → 생성. CLI와 API가 함께 쓴다.

    모델은 호출하는 쪽에서 만들어 넘긴다. 서버가 한 번 올린 Reranker를 다시 쓸 수 있게 하기 위해서다.
    DB 연결은 검색하는 동안만 연다. document_ids가 None이면 전체 문서에서 찾는다.
    """
    with psycopg.connect(dsn) as conn:
        found = retrieve(conn, question, embed, embed_model, instruction, k, document_ids)
    reranked = rerank(found, reranker, top_n)
    context = build_context(reranked, budget)
    return generate_answer(question, context, chat, generator), reranked


# ---------------------------------------------------------------- 기록

def record_row(answer: Answer, reranked: RerankResult, reranker_device: str | None = None) -> dict[str, Any]:
    """한 질문의 실행 기록. 같은 질문을 설정을 바꿔 다시 돌렸을 때 나란히 비교하기 위한 것."""
    search, query, ctx, chat = reranked.search, reranked.search.query, answer.context, answer.chat
    return {
        "answered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question": answer.question,
        "instruction": query.instruction,
        "formats": {"input": INPUT_FORMAT, "query": query.query_format, "rerank": reranked.rerank_format,
                    "context": ctx.context_format, "prompt": answer.prompt_format},
        "models": {
            "embedding": {"name": query.model.name, "digest": query.model.digest,
                          "dimensions": query.model.dimensions},
            "reranker": {"name": reranked.model, "revision": reranked.revision, "device": reranker_device},
            "generator": asdict(answer.model),
        },
        "options": answer.options,
        "prompt_hash": prompt_hash(answer.messages),
        "candidates": [{"chunk_id": r.candidate.chunk_id, "label": candidate_label(r.candidate),
                        "embedding_rank": r.candidate.rank, "similarity": r.candidate.similarity,
                        "rerank_rank": r.rank, "rerank_score": r.score} for r in reranked.ranked],
        "context": {"sources": [asdict(s) for s in ctx.sources],
                    "dropped": [d.candidate.chunk_id for d in ctx.dropped],
                    "estimated_tokens": ctx.estimated_tokens, "budget": ctx.budget},
        "answer": chat.content,
        "citations": asdict(answer.citations),
        "warnings": answer.warnings,
        "done_reason": chat.done_reason,
        "tokens": {"estimated_prompt": answer.estimated_prompt_tokens, "prompt": chat.prompt_tokens,
                   "output": chat.output_tokens, "thinking_chars": len(chat.thinking)},
        "seconds": {"embed": query.seconds, "search": search.seconds, "rerank": reranked.seconds,
                    "generate": chat.seconds},
    }


def append_jsonl(row: dict[str, Any], dest: Path) -> None:
    """한 줄씩 덧붙인다. 이전 기록은 건드리지 않는다."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- 출력

def print_answer(answer: Answer, show_context: bool = False) -> None:
    if show_context:
        print(f"{answer.context.text}\n\n{'=' * 60}")
    print(answer.chat.content.strip())
    if answer.citations.cited:
        print("\n출처")
        for n in answer.citations.cited:
            s = answer.context.source(n)
            print(f"[{n}] {s.heading}  (Reranker {s.rerank_score:.3f}, {s.chunk_id.rsplit(':', 1)[-1]})")
    unused = [s.number for s in answer.context.sources if s.number not in answer.citations.cited]
    if unused and not answer.citations.no_answer:
        print(f"인용하지 않은 근거: {unused}")
    for warning in answer.warnings:
        print(f"경고: {warning}")
    chat = answer.chat
    print(f"\n{answer.model.name} · 입력 {chat.prompt_tokens}토큰(어림 {answer.estimated_prompt_tokens}) · "
          f"출력 {chat.output_tokens}토큰 · 생성 {chat.seconds}초")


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
    parser.add_argument("--device", choices=["cuda", "cpu"], help="Reranker 장치. 기본: GPU를 쓸 수 있으면 cuda")
    parser.add_argument("--generator", default=DEFAULT_GENERATOR, help="답변 생성 모델 (Ollama)")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--dsn", default=DEFAULT_DSN, help="libpq 접속 문자열(비밀번호 제외)")
    parser.add_argument("--show-context", action="store_true", help="근거 묶음도 출력")
    parser.add_argument("--no-save", action="store_true", help="실행 기록을 남기지 않음")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="실행 기록 파일")
    args = parser.parse_args()

    try:
        if args.top_n < 1:
            raise ValueError("-n은 1 이상이어야 합니다")
        instruction = resolve_instruction(args.instruction, args.instruction_text)
        generator = ollama_chat_model(args.generator, args.ollama_url)
        model = ollama_model_info(args.model, args.ollama_url, None)
        embed = ollama_embedder(args.model, args.ollama_url)
        reranker = QwenReranker(args.reranker, device=args.device)
        answer, reranked = answer_question(
            args.question, dsn=args.dsn, embed=embed, embed_model=model, reranker=reranker,
            chat=ollama_chat(args.generator, args.ollama_url), generator=generator,
            instruction=instruction, k=args.k, top_n=args.top_n, budget=args.budget)
    except (OSError, ValueError, psycopg.Error) as error:
        raise SystemExit(f"답변 실패: {error}")
    print_answer(answer, args.show_context)
    if not args.no_save:
        append_jsonl(record_row(answer, reranked, reranker.device), args.output)
        print(f"기록: {args.output}")


if __name__ == "__main__":
    main()
