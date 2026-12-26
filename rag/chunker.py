"""blocks.jsonl -> chunks.jsonl. 제목과 강조를 기준으로 나누는 구조 청킹.

python -m rag.chunker data/cleaned/Guideline.blocks.jsonl
python -m rag.chunker data/cleaned -o data/chunks --max-tokens 512

토큰 수는 Ollama 임베딩 모델이 실제로 읽은 토큰 수(prompt_eval_count)로 계산한다.
"""
import argparse
import hashlib
import json
import re
import urllib.request
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

TokenCounter = Callable[[str], int]

# 이보다 긴 굵은 블록은 제목이 아니라 강조된 본문으로 본다.
MAX_HEADING_CHARS = 100

ROMAN = "ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩⅪⅫⅰⅱⅲⅳⅴⅵⅶⅷⅸⅹⅺⅻ"


# ---------------------------------------------------------------- 제목 계층

def heading_shape(text: str) -> str | None:
    """제목 앞머리의 번호 모양. 번호가 없으면 None.

    예: "제1장 총칙" -> "제0장", "<별표1> …" -> "<별표0>", "Ⅱ. …" -> "Ⅰ.", "부 칙" -> None
    """
    parts = text.split(maxsplit=1)
    if not parts:
        return None
    shape = re.sub(r"\d+", "0", parts[0])
    shape = re.sub(f"[{ROMAN}]+", "Ⅰ", shape)
    shape = re.sub(r"[\u2460-\u2473]", "①", shape)  # ①~⑳
    if re.fullmatch(r"[IVXivx]+[.)]", shape):
        shape = "I" + shape[-1]
    elif re.fullmatch(r"[가-하][.)]", shape):
        shape = "가" + shape[-1]
    elif re.fullmatch(r"[A-Za-z][.)]", shape):
        shape = "A" + shape[-1]
    if re.search(r"[0Ⅰ①]", shape) or re.fullmatch(r"[IA가][.)]", shape):
        return shape
    return None


@dataclass
class Outline:
    """현재 제목 경로. 번호 모양이 같은 제목끼리 같은 층으로 본다.

    - 이미 경로에 있는 모양: 그 층의 제목을 교체하고 아래 층을 지운다.
    - 처음 보는 모양: 가장 깊은 번호 제목의 하위로 넣는다. 번호 제목이 없으면 맨 위 층이다.
    - 번호 없는 제목: 맨 위 층으로 돌아간다.
    """
    stack: list[tuple[str | None, str]] = field(default_factory=list)

    def push(self, text: str) -> None:
        shape = heading_shape(text)
        if shape is None:
            self.stack = [(None, text)]
            return
        for depth, (seen, _) in enumerate(self.stack):
            if seen == shape:
                self.stack = self.stack[:depth] + [(shape, text)]
                return
        numbered = [depth for depth, (seen, _) in enumerate(self.stack) if seen is not None]
        depth = numbered[-1] + 1 if numbered else 0
        self.stack = self.stack[:depth] + [(shape, text)]

    def set_level(self, level: int, text: str) -> None:
        """Docling이 준 제목 수준(1부터)을 그대로 쓴다."""
        self.stack = self.stack[:max(level - 1, 0)] + [(heading_shape(text), text)]

    @property
    def path(self) -> list[str]:
        return [text for _, text in self.stack]


def standalone_heading(block: dict) -> bool:
    """줄 전체가 제목인 블록: Docling 제목 label, 또는 짧고 전체가 굵은 한 줄."""
    if block["type"] != "text":
        return False
    if block["original_label"] in {"title", "section_header"}:
        return True
    text: str = block["clean_text"]
    bold = bool((block.get("formatting") or {}).get("bold"))
    return bold and "\n" not in text and len(text) <= MAX_HEADING_CHARS


def runin_heading(block: dict) -> str | None:
    """문단 앞부분만 굵으면 그 부분을 제목으로 돌려준다. 예: "제1조(목적) 이 지침은 …"."""
    spans: list[dict] = block.get("spans") or []
    if len(spans) < 2 or not spans[0]["formatting"].get("bold"):
        return None
    if all(span["formatting"].get("bold") for span in spans):
        return None
    head = block["raw_text"][spans[0]["start"]:spans[0]["end"]]
    return " ".join(head.split()) or None


# ---------------------------------------------------------------- 구간

@dataclass
class Section:
    path: list[str]
    kind: str  # "text" | "table"
    blocks: list[dict] = field(default_factory=list)
    caption: str | None = None


def build_sections(blocks: list[dict]) -> tuple[list[Section], Counter[str]]:
    """블록을 제목 사이 구간으로 묶는다. 제목만 있는 구간은 만들지 않는다."""
    outline = Outline()
    sections: list[Section] = []
    current: Section | None = None
    stats: Counter[str] = Counter()

    for index, block in enumerate(blocks):
        if standalone_heading(block):
            level = block.get("level")
            if block["original_label"] == "section_header" and isinstance(level, int):
                outline.set_level(level, block["clean_text"])
            else:
                outline.push(block["clean_text"])
            stats["standalone_headings"] += 1
            current = None
            continue

        if block["type"] == "table":
            previous = blocks[index - 1] if index else None
            caption = previous["clean_text"] if previous and standalone_heading(previous) else None
            sections.append(Section(outline.path, "table", [block], caption))
            current = None
            continue

        head = runin_heading(block)
        if head is not None:
            stats["runin_headings"] += 1
        if head is not None or current is None:
            current = Section(outline.path + ([head] if head else []), "text")
            sections.append(current)
        current.blocks.append(block)

    return sections, stats


# ---------------------------------------------------------------- 분할

@dataclass(frozen=True)
class Piece:
    """블록 clean_text의 [start, end) 구간."""
    block: dict
    start: int
    end: int
    method: str = "block"

    @property
    def text(self) -> str:
        return self.block["clean_text"][self.start:self.end]


SPLITTERS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("newline", re.compile(r"\n+")),
    ("sentence", re.compile(r"(?<=[.!?])\s+")),
)


def join_pieces(pieces: list[Piece]) -> str:
    """같은 블록에서 이어진 조각은 원래 사이 문자열로, 다른 블록끼리는 줄바꿈으로 잇는다."""
    out: list[str] = []
    for i, piece in enumerate(pieces):
        if i:
            prev = pieces[i - 1]
            same = prev.block is piece.block and prev.end <= piece.start
            out.append(piece.block["clean_text"][prev.end:piece.start] if same else "\n")
        out.append(piece.text)
    return "".join(out)


def cut(piece: Piece, pattern: re.Pattern[str], method: str) -> list[Piece]:
    parts: list[Piece] = []
    start = piece.start
    for match in pattern.finditer(piece.text):
        end = piece.start + match.start()
        if end > start:
            parts.append(Piece(piece.block, start, end, method))
        start = piece.start + match.end()
    if piece.end > start:
        parts.append(Piece(piece.block, start, piece.end, method))
    return parts


def split_piece(piece: Piece, fits: Callable[[list[Piece]], bool]) -> list[Piece]:
    """상한을 넘는 조각을 줄바꿈 -> 문장 -> 글자 절반 순으로 나눈다."""
    if fits([piece]):
        return [piece]
    for method, pattern in SPLITTERS:
        parts = cut(piece, pattern, method)
        if len(parts) > 1:
            return [small for part in parts for small in split_piece(part, fits)]
    if piece.end - piece.start <= 1:
        raise ValueError(f"한 글자도 상한에 들어가지 않습니다: {piece.block['block_id']}")
    middle = (piece.start + piece.end) // 2
    halves = [Piece(piece.block, piece.start, middle, "hard"),
              Piece(piece.block, middle, piece.end, "hard")]
    return [small for half in halves for small in split_piece(half, fits)]


def embedding_text(path: list[str], body: str) -> str:
    """제목 경로 + 본문. 본문이 이미 마지막 제목으로 시작하면(run-in 제목) 경로에서 뺀다."""
    if path and body.startswith(path[-1]):
        path = path[:-1]
    return (" > ".join(path) + "\n" + body) if path else body


def pack_section(section: Section, count: TokenCounter, max_tokens: int) -> list[list[Piece]]:
    """블록 경계를 우선해 상한 안에서 조각을 순서대로 채운다."""
    def fits(pieces: list[Piece]) -> bool:
        return count(embedding_text(section.path, join_pieces(pieces))) <= max_tokens

    whole = [Piece(block, 0, len(block["clean_text"])) for block in section.blocks]
    if fits(whole):
        return [whole]
    groups: list[list[Piece]] = []
    current: list[Piece] = []
    for small in (s for piece in whole for s in split_piece(piece, fits)):
        if current and not fits(current + [small]):
            groups.append(current)
            current = []
        current.append(small)
    if current:
        groups.append(current)
    return groups


def source_ranges(pieces: list[Piece]) -> list[dict]:
    """청크가 덮는 블록과 clean_text 안의 위치. 같은 블록의 연속 조각은 합친다."""
    ranges: list[dict] = []
    for piece in pieces:
        block_id = piece.block["block_id"]
        if ranges and ranges[-1]["block_id"] == block_id:
            ranges[-1]["end"] = piece.end
        else:
            ranges.append({"block_id": block_id, "start": piece.start, "end": piece.end})
    return ranges


def section_id(parse_id: str, path: list[str]) -> str | None:
    if not path:
        return None
    digest = hashlib.sha256("\x1f".join(path).encode("utf-8")).hexdigest()[:16]
    return f"{parse_id}:s{digest}"


def build_chunks(blocks: list[dict], count: TokenCounter,
                 max_tokens: int = 512) -> tuple[list[dict], dict[str, int]]:
    sections, stats = build_sections(blocks)
    chunks: list[dict] = []
    for section in sections:
        for pieces in pack_section(section, count, max_tokens):
            first = pieces[0].block
            body = join_pieces(pieces)
            embed = embedding_text(section.path, body)
            chunks.append({
                # 청크 번호는 파싱 결과(parse_id)에 따라 달라지므로 문서 ID가 아니라 parse_id에 붙인다
                "chunk_id": f"{first['parse_id']}:c{len(chunks):04d}",
                "document_id": first["document_id"],
                "parse_id": first["parse_id"],
                "source_file": first["source_file"],
                "order": len(chunks),
                "content_type": section.kind,
                "section_path": section.path,
                "parent_id": section_id(first["parse_id"], section.path),
                "previous_chunk_id": None,
                "next_chunk_id": None,
                "caption": section.caption,
                "text": body,
                "embedding_text": embed,
                "token_count": count(embed),
                "split_methods": sorted({piece.method for piece in pieces}),
                "source": {
                    "block_ids": list(dict.fromkeys(p.block["block_id"] for p in pieces)),
                    "ranges": source_ranges(pieces),
                },
            })
    for prev, nxt in zip(chunks, chunks[1:]):
        prev["next_chunk_id"] = nxt["chunk_id"]
        nxt["previous_chunk_id"] = prev["chunk_id"]

    stats["sections"] = len(sections)
    stats["chunks"] = len(chunks)
    stats.update(f"{c['content_type']}_chunks" for c in chunks)
    stats.update(f"split_{m}" for c in chunks for m in c["split_methods"])
    if chunks:
        stats["max_tokens_seen"] = max(c["token_count"] for c in chunks)
    return chunks, dict(stats)


# ---------------------------------------------------------------- 실행

def ollama_token_counter(model: str, url: str) -> TokenCounter:
    """Ollama /api/embed의 prompt_eval_count. 같은 문자열은 한 번만 요청한다."""
    cache: dict[str, int] = {}

    def count(text: str) -> int:
        if text not in cache:
            payload = json.dumps({"model": model, "input": text, "truncate": False}).encode()
            request = urllib.request.Request(f"{url.rstrip('/')}/api/embed", data=payload,
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=120) as response:
                cache[text] = int(json.load(response)["prompt_eval_count"])
        return cache[text]

    return count


def process_file(source: Path, output_dir: Path, count: TokenCounter,
                 max_tokens: int) -> tuple[Path, dict[str, int]]:
    with source.open(encoding="utf-8") as f:
        blocks = [json.loads(line) for line in f if line.strip()]
    chunks, stats = build_chunks(blocks, count, max_tokens)
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / source.name.replace(".blocks.jsonl", ".chunks.jsonl")
    with NamedTemporaryFile("w", encoding="utf-8", dir=output_dir, delete=False) as f:
        temp = Path(f.name)
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    temp.replace(dest)
    return dest, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="blocks.jsonl 파일 또는 폴더")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("data/chunks"))
    parser.add_argument("--max-tokens", type=int, default=512, help="제목 경로를 포함한 임베딩 입력 상한")
    parser.add_argument("--model", default="qwen3-embedding:0.6b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    args = parser.parse_args()
    files = sorted(args.source.glob("*.blocks.jsonl")) if args.source.is_dir() else [args.source]
    if not files:
        parser.error("blocks.jsonl 파일이 없습니다.")
    count = ollama_token_counter(args.model, args.ollama_url)
    failed = 0
    for file in files:
        try:
            dest, stats = process_file(file, args.output_dir, count, args.max_tokens)
            print(dest, stats)
        except (OSError, ValueError, KeyError) as error:
            print(f"처리 실패 [{file}]: {error}")
            failed += 1
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
