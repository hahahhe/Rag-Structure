import hashlib
import json
import platform
import time
from collections import Counter
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

from docling.document_converter import DocumentConverter
from docling_core.types.doc import DocItemLabel

from rag.clean_blocks import parse_digest


# 1. 경로 설정
SOURCE_FILE = Path("data/Guideline.docx")

OUTPUT_DIR = Path("data/parsed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

file_name = SOURCE_FILE.stem

# 실행 기록은 별도 폴더에 저장 (data/parsed의 *.json은 clean_blocks.py의 입력)
RUN_DIR = Path("data/runs")


def sha256_file(path: Path) -> str:
    """원본 파일의 SHA-256. 같은 파일이면 파서 버전과 무관하게 같은 값."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


# 2. 문서 변환
converter = DocumentConverter()

print(f"변환 시작: {SOURCE_FILE}")

source_sha256: str = sha256_file(SOURCE_FILE)
started_at: str = datetime.now().astimezone().isoformat(timespec="seconds")
start_time = time.perf_counter()

result = converter.convert(SOURCE_FILE)
doc = result.document

elapsed = time.perf_counter() - start_time

print(f"변환 완료: {elapsed:.2f}초")


# 3. Markdown 저장
markdown_output = doc.export_to_markdown()

md_path = OUTPUT_DIR / f"{file_name}.md"
md_path.write_text(markdown_output, encoding="utf-8")


# 4. HTML 저장
html_output = doc.export_to_html()

html_path = OUTPUT_DIR / f"{file_name}.html"
html_path.write_text(html_output, encoding="utf-8")


# 5. JSON 저장
json_path = OUTPUT_DIR / f"{file_name}.json"

json_output = doc.export_to_dict()

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(
        json_output,
        f,
        ensure_ascii=False,
        indent=2
    )


# 6. 문서 요소 분석
label_counts: Counter[str] = Counter()

for item, level in doc.iterate_items():
    label_counts[item.label.value] += 1


print("\n[Document Statistics]")
print("-" * 50)

for label, count in label_counts.most_common():
    print(f"{label:20} | {count:5}")


# 실행 기록 저장
run_record: dict[str, object] = {
    "source_file": SOURCE_FILE.as_posix(),
    "source_sha256": source_sha256,
    "source_bytes": SOURCE_FILE.stat().st_size,
    # clean_blocks.py가 입력 JSON이 이 실행의 결과인지 확인할 때 쓴다
    "parse_id": parse_digest(json_output),
    "started_at": started_at,
    "convert_seconds": round(elapsed, 2),
    "versions": {
        "python": platform.python_version(),
        "docling": version("docling"),
        "docling-core": version("docling-core"),
    },
    "label_counts": dict(label_counts),
    "outputs": [path.as_posix() for path in (md_path, html_path, json_path)],
}

RUN_DIR.mkdir(parents=True, exist_ok=True)
run_path: Path = RUN_DIR / f"{file_name}.run.json"
run_path.write_text(
    json.dumps(run_record, ensure_ascii=False, indent=2),
    encoding="utf-8",
)


# 7. 제목 및 섹션 구조 확인
print("\n[Document Headers]")
print("-" * 50)

for item, level in doc.iterate_items():

    if item.label in (
        DocItemLabel.TITLE,
        DocItemLabel.SECTION_HEADER
    ):
        indent = "  " * level

        print(
            f"{indent}"
            f"[{item.label.value}] "
            f"{item.text}"
        )


# 8. 문서 요소 미리보기
print("\n[Document Items Preview]")
print("-" * 50)

for idx, (item, level) in enumerate(doc.iterate_items()):

    if idx >= 30:
        break

    text = getattr(item, "text", "")

    print(
        f"{idx:03d} | "
        f"Level {level} | "
        f"{item.label.value:20} | "
        f"{text[:80]}"
    )


# 9. 저장 결과
print("\n[Output Files]")
print(f"Markdown: {md_path.resolve()}")
print(f"HTML    : {html_path.resolve()}")
print(f"JSON    : {json_path.resolve()}")
print(f"Run log : {run_path.resolve()}")