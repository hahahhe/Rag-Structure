"""규정 문서용 연결 층. chunks.jsonl에 조·항 주소(address)를 붙인다.

python regulation_links.py data/chunks/Guideline.chunks.jsonl
python regulation_links.py data/chunks              # 폴더 안의 *.chunks.jsonl
python regulation_links.py data/chunks -o data/linked

chunker.py의 범용 결과를 읽어 규정 문서 패턴(제N조, 부칙, 별표, ①)만 해석한다.
이 단계를 건너뛰어도 청크는 그대로 쓸 수 있다. 출력 위치를 주지 않으면 입력 파일을 갱신한다.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

ARTICLE = re.compile(r"^제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")
SUPPLEMENT = re.compile(r"^부\s*칙\s*(.*)$")
APPENDIX = re.compile(r"^[<\[(〈]?\s*(별표|별지)\s*(\d+)")
CIRCLED = re.compile(r"[\u2460-\u2473]")  # ①~⑳


def parse_article(heading: str) -> str | None:
    """"제6조의1(…)" -> "6의1". 조 제목이 아니면 None."""
    match = ARTICLE.match(heading)
    if not match:
        return None
    number, branch = match.groups()
    return f"{int(number)}의{int(branch)}" if branch else str(int(number))


def parse_scope(path: list[str], article: str | None) -> str | None:
    """제목 경로에서 본칙·부칙·별표를 구분한다. 부칙은 날짜까지 붙여 개정본별로 구분한다."""
    for heading in path:
        supplement = SUPPLEMENT.match(heading)
        if supplement:
            label = " ".join(supplement.group(1).split())
            return f"부칙 {label}" if label else "부칙"
        appendix = APPENDIX.match(heading)
        if appendix:
            return f"{appendix.group(1)}{int(appendix.group(2))}"
    return "본칙" if article is not None else None


def find_paragraphs(text: str, heading: str | None) -> list[dict]:
    """항 표기(①~⑳)의 위치. 문단 첫머리, 줄 첫머리, 조 제목 바로 뒤에 있는 것만 항으로 본다.

    본문 중간의 ①은 인용일 수 있으므로 항으로 보지 않는다. start/end는 청크 text 기준이다.
    """
    after_heading = len(heading) + 1 if heading and text.startswith(heading) else -1
    starts: list[tuple[int, int]] = []
    for match in CIRCLED.finditer(text):
        pos = match.start()
        if pos == 0 or text[pos - 1] == "\n" or pos == after_heading:
            starts.append((pos, ord(match.group()) - 0x245F))
    return [{"no": no, "start": pos, "end": starts[i + 1][0] if i + 1 < len(starts) else len(text)}
            for i, (pos, no) in enumerate(starts)]


def build_address(chunk: dict) -> dict | None:
    path: list[str] = chunk.get("section_path") or []
    heading = path[-1] if path else None
    article = parse_article(heading) if heading else None
    scope = parse_scope(path, article)
    if scope is None:
        return None
    return {
        "scope": scope,
        "article": article,
        "paragraphs": find_paragraphs(chunk["text"], heading if article else None),
    }


def annotate(chunks: list[dict]) -> dict[str, int]:
    stats: Counter[str] = Counter()
    owners: dict[tuple[str, str], str | None] = {}
    for chunk in chunks:
        address = build_address(chunk)
        chunk["address"] = address
        if address is None:
            stats["no_address"] += 1
            continue
        stats[f"scope_{address['scope'].split()[0]}"] += 1
        if address["article"] is None:
            continue
        stats["article_chunks"] += 1
        paragraphs = address["paragraphs"]
        stats["paragraphs"] += len(paragraphs)
        if [p["no"] for p in paragraphs] != list(range(1, len(paragraphs) + 1)):
            stats["paragraph_order_mismatch"] += 1
        # 같은 주소가 서로 다른 구간에 나오면 참조 대상이 하나로 정해지지 않는다.
        key = (address["scope"], address["article"])
        if key in owners and owners[key] != chunk.get("parent_id"):
            stats["duplicate_addresses"] += 1
        owners.setdefault(key, chunk.get("parent_id"))
    return dict(stats)


def process_file(source: Path, output_dir: Path | None) -> tuple[Path, dict[str, int]]:
    with source.open(encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    stats = annotate(chunks)
    dest_dir = output_dir or source.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / source.name
    with NamedTemporaryFile("w", encoding="utf-8", dir=dest_dir, delete=False) as f:
        temp = Path(f.name)
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    temp.replace(dest)
    return dest, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="chunks.jsonl 파일 또는 폴더")
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="생략하면 입력 파일을 갱신")
    args = parser.parse_args()
    files = sorted(args.source.glob("*.chunks.jsonl")) if args.source.is_dir() else [args.source]
    if not files:
        parser.error("chunks.jsonl 파일이 없습니다.")
    failed = 0
    for file in files:
        try:
            dest, stats = process_file(file, args.output_dir)
            print(dest, stats)
        except (OSError, ValueError, KeyError) as error:
            print(f"처리 실패 [{file}]: {error}")
            failed += 1
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
