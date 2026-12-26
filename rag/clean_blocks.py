"""Docling JSON -> UTF-8 JSONL. Python 3.10+, 외부 패키지 불필요.

python -m rag.clean_blocks data/parsed/Guideline.json
python -m rag.clean_blocks data/parsed -o data/cleaned --runs-dir data/runs
원본 JSON 보관. source_ref는 해당 JSON 내의 위치.

document_id는 원본 파일의 SHA-256으로, document_parser.py의 실행 기록(<문서>.run.json)에서 읽는다.
parse_id는 Docling JSON의 해시다. source_ref는 Docling이 붙인 번호라 파서가 바뀌면 같은 번호가
다른 문단을 가리킬 수 있으므로, block_id는 parse_id를 앞에 붙인다.
"""
import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile


def parse_digest(doc: dict) -> str:
    """Docling JSON의 해시. 키 순서와 들여쓰기에 영향받지 않도록 정규화해서 계산한다."""
    canonical = json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def load_run(json_path: Path, runs_dir: Path, parse_id: str) -> dict:
    """입력 JSON을 만든 실행 기록. 기록이 없거나 다른 실행의 것이면 멈춘다."""
    run_path = runs_dir / f"{json_path.stem}.run.json"
    if not run_path.is_file():
        raise ValueError(f"실행 기록이 없습니다: {run_path} (document_parser.py를 먼저 실행)")
    run: dict = json.loads(run_path.read_text(encoding="utf-8"))
    if run.get("parse_id") != parse_id:
        raise ValueError(f"실행 기록의 parse_id가 입력 JSON과 다릅니다: {run_path} "
                         "(document_parser.py를 다시 실행)")
    if not run.get("source_sha256"):
        raise ValueError(f"실행 기록에 source_sha256이 없습니다: {run_path}")
    return run


def clean_text(text: str, label: str = "text") -> str:
    """일반 문단의 가로 공백만 정리한다. 줄바꿈과 ①, Ⅰ 등은 유지한다."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if label in {"code", "formula"}:
        return text
    text = unicodedata.normalize("NFC", text)
    if label == "list_item":
        return text.rstrip()
    return re.sub(r"[ \t\u00a0\u3000]+", " ", text).strip()


def table_text(data: dict, clean: bool) -> str:
    """행별 탭 구분 미리보기. 병합 영역에도 값을 반복해 각 행의 의미를 유지한다."""
    rows = [[""] * data["num_cols"] for _ in range(data["num_rows"])]
    for cell in data["table_cells"]:
        value = cell.get("text", "")
        if clean:
            value = clean_text(value)
        r, c = cell["start_row_offset_idx"], cell["start_col_offset_idx"]
        end_r = cell.get("end_row_offset_idx", r + cell.get("row_span", 1))
        end_c = cell.get("end_col_offset_idx", c + cell.get("col_span", 1))
        if not (0 <= r < end_r <= data["num_rows"] and 0 <= c < end_c <= data["num_cols"]):
            raise ValueError(f"표 셀 범위 오류: {r}, {c}")
        for i in range(r, end_r):
            for j in range(c, end_c):
                rows[i][j] = value
    return "\n".join("\t".join(row) for row in rows)


def merge_inline(members: list[dict]) -> tuple[str, list[dict]]:
    """한 문단을 이루는 run들을 원문 그대로 이어 붙인다.

    spans의 start/end는 clean_text가 아닌 raw_text 기준 문자 위치다.
    """
    parts: list[str] = []
    spans: list[dict] = []
    offset = 0
    for node in members:
        text: str = node.get("orig", node.get("text", "")) or ""
        span = {
            "source_ref": node["self_ref"],
            "start": offset,
            "end": offset + len(text),
            "formatting": node.get("formatting") or {},
        }
        if "hyperlink" in node:
            span["hyperlink"] = node["hyperlink"]
        parts.append(text)
        spans.append(span)
        offset += len(text)
    return "".join(parts), spans


def build_blocks(doc: dict, document_id: str,
                 include_furniture: bool = False) -> tuple[list[dict], dict[str, int]]:
    """body.children 순서대로 순회한다.

    inline 그룹은 문단 블록 하나로 합치고, 그 밖의 그룹은 경로로만 기록한다.
    document_id는 원본 파일의 SHA-256이다.
    """
    if not isinstance(doc.get("body", {}).get("children"), list):
        raise ValueError("Docling JSON의 body.children이 필요합니다.")
    nodes = {x["self_ref"]: x for collection in doc.values()
             if isinstance(collection, list) for x in collection
             if isinstance(x, dict) and "self_ref" in x}
    origin = doc.get("origin") or {}
    source = origin.get("filename") or doc.get("name", "")
    parse_id = parse_digest(doc)
    stats: Counter[str] = Counter()
    blocks: list[dict] = []
    seen: set[str] = set()

    def inline_members(node: dict, root: str) -> list[dict] | None:
        """inline 그룹의 자식이 모두 하위 요소 없는 텍스트일 때만 병합 대상으로 돌려준다."""
        refs = [edge["$ref"] for edge in node.get("children", [])]
        if not all(r.startswith("#/texts/") and r in nodes and r not in seen
                   and not nodes[r].get("children") for r in refs):
            return None
        return [nodes[r] for r in refs
                if include_furniture or nodes[r].get("content_layer", root) != "furniture"]

    def visit(ref: str, path: list[str], root: str, active: set[str]) -> None:
        if ref in active:
            raise ValueError(f"순환 참조: {ref}")
        if ref in seen:
            stats["repeated_refs"] += 1
            return
        if ref not in nodes:
            raise ValueError(f"해결할 수 없는 참조: {ref}")
        seen.add(ref)
        node = nodes[ref]
        label = node.get("label", "unknown")
        layer = node.get("content_layer", root)
        if layer == "furniture" and not include_furniture:
            stats["excluded_furniture_subtrees"] += 1
            return

        is_table = ref.startswith("#/tables/")
        is_group = ref.startswith("#/groups/")
        cell_refs: set[str] = set()
        members: list[dict] | None = None
        if is_group and label == "inline":
            members = inline_members(node, root)
            if members is None:
                stats["unmerged_inline_groups"] += 1
        spans: list[dict] = []
        if is_table:
            data = node["data"]
            raw, clean = table_text(data, False), table_text(data, True)
            cell_refs = {c["ref"]["$ref"] for c in data["table_cells"] if c.get("ref")}
            kind = "table"
        elif members is not None:
            raw, spans = merge_inline(members)
            seen.update(m["self_ref"] for m in members)
            # code/formula가 섞인 문단은 공백을 건드리지 않는다.
            verbatim = any(m.get("label") in {"code", "formula"} for m in members)
            clean = clean_text(raw, "code" if verbatim else "text")
            kind = "text"
        else:
            raw = node.get("orig", node.get("text", "")) or ""
            clean = clean_text(raw, label)
            kind = "text" if ref.startswith("#/texts/") else label

        if not is_group or members is not None:
            if kind == "text" and not clean.strip():
                stats["empty_texts"] += 1
            else:
                block = {
                    "document_id": document_id,
                    "parse_id": parse_id,
                    "source_file": source,
                    "block_id": f"{parse_id}:{ref}",
                    "order": len(blocks),
                    "source_ref": ref,
                    "source_parent": path[-1],
                    "source_path": path,
                    "source_level": len(path),
                    "content_layer": layer,
                    "type": kind,
                    "original_label": label,
                    "raw_text": raw,
                    "clean_text": clean,
                    "formatting": node.get("formatting") or {},
                    "prov": node.get("prov", []),
                }
                for key in ("marker", "enumerated", "level", "captions", "footnotes", "hyperlink"):
                    if key in node:
                        block[key] = node[key]
                if members is not None:
                    # 서식이 run마다 다르면 블록 서식은 비우고 spans를 본다.
                    formats = [span["formatting"] for span in spans]
                    same = bool(formats) and all(f == formats[0] for f in formats)
                    block["formatting"] = formats[0] if same else {}
                    block["prov"] = [p for m in members for p in m.get("prov", [])]
                    block["spans"] = spans
                    stats["merged_inline_blocks"] += 1
                if is_table:
                    # grid는 셀을 펼친 중복 데이터이므로 제외한다.
                    block["table"] = {k: v for k, v in data.items() if k != "grid"}
                blocks.append(block)
                stats[f"{kind}_blocks"] += 1
                if clean != raw:
                    stats["changed_blocks"] += 1

        if members is not None:
            return

        for edge in node.get("children", []):
            child = edge["$ref"]
            if child in cell_refs:
                stats["cell_refs_in_table"] += 1
                continue
            visit(child, path + [ref], root, active | {ref})

    roots = ("body", "furniture") if include_furniture else ("body",)
    for root in roots:
        for edge in doc.get(root, {}).get("children", []):
            visit(edge["$ref"], ["#/" + root], root, set())
    stats["total_blocks"] = len(blocks)
    return blocks, dict(stats)


def process_file(source: Path, output_dir: Path, runs_dir: Path,
                 include_furniture: bool = False) -> tuple[Path, dict[str, int]]:
    doc = json.loads(source.read_text(encoding="utf-8-sig"))
    run = load_run(source, runs_dir, parse_digest(doc))
    blocks, stats = build_blocks(doc, run["source_sha256"], include_furniture)
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / (source.stem + ".blocks.jsonl")
    with NamedTemporaryFile("w", encoding="utf-8", dir=output_dir, delete=False) as f:
        temp = Path(f.name)
        for block in blocks:
            f.write(json.dumps(block, ensure_ascii=False) + "\n")
    temp.replace(dest)
    return dest, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Docling JSON 파일 또는 폴더")
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("data/cleaned"))
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"),
                        help="document_parser.py의 실행 기록 폴더")
    parser.add_argument("--include-furniture", action="store_true", help="머리말·꼬리말 레이어도 포함")
    args = parser.parse_args()
    files = sorted(args.source.glob("*.json")) if args.source.is_dir() else [args.source]
    if not files:
        parser.error("JSON 파일이 없습니다.")
    failed = 0
    for file in files:
        try:
            dest, stats = process_file(file, args.output_dir, args.runs_dir, args.include_furniture)
            print(dest, stats)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            print(f"처리 실패 [{file}]: {error}")
            failed += 1
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
