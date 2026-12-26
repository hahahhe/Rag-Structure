"""규정 문서용 연결 층. chunks.jsonl에 조·항 주소(address), 참조(references),
정의 용어(defines, term_uses)를 붙이고, embedding_text의 법령 약칭을 원래 이름으로 바꾼다.

python -m rag.regulation_links data/chunks/Guideline.chunks.jsonl
python -m rag.regulation_links data/chunks              # 폴더 안의 *.chunks.jsonl
python -m rag.regulation_links data/chunks -o data/linked

chunker.py의 범용 결과를 읽어 규정 문서 패턴(제N조, 부칙, 별표, ①)만 해석한다.
이 단계를 건너뛰어도 청크는 그대로 쓸 수 있다. 출력 위치를 주지 않으면 입력 파일을 갱신한다.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from rag.chunker import embedding_text

ARTICLE = re.compile(r"^제\s*(\d+)\s*조(?:\s*의\s*(\d+))?")
SUPPLEMENT = re.compile(r"^부\s*칙\s*(.*)$")
APPENDIX = re.compile(r"^[<\[(〈]?\s*(별표|별지)\s*(\d+)")
CHAPTER = re.compile(r"^제\s*(\d+)\s*장")
CIRCLED = re.compile(r"[\u2460-\u2473]")  # ①~⑳
# 부칙 제목의 출처. "<2019. 3. 28.>"은 이 문서의 개정, "문서이름<날짜>"는 다른 문서의 개정에 따른 부칙
SUPPLEMENT_SOURCE = re.compile(r"^(?P<document>[^<〈]*?)\s*[<〈](?P<inside>[^>〉]*)[>〉]")
DATE = re.compile(r"\d{4}\s*\.\s*\d{1,2}\s*\.\s*\d{1,2}\s*\.?")

# 「공공기관의 운영에 관한 법률」(이하 “법”이라 한다) 같은 약칭 정의
ALIAS_DEFINITION = re.compile(
    r"「(?P<law>[^」\n]+)」\s*\(\s*이하\s*[“\"']?(?P<alias>[^”\"'\s)]+?)[”\"']?\s*(?:이)?라\s*한다\s*\)")
# 앞 참조와 이 연결어로만 떨어진 참조는 앞 참조의 법령·조를 물려받는다. "법 제4조 및 제6조"의 제6조
CHAIN_GAP = re.compile(r"\s*(?:및|와|과|또는|이나|,|·|ㆍ|･|부터|내지)\s*")
# 「」 없이 쓴 법령명. "산업안전보건법 제10조"를 이 문서의 제10조로 잘못 잇지 않기 위한 것
BARE_LAW = re.compile(r"([가-힣]{2,}(?:법|법률|시행령|시행규칙))\s*$")
# 정의 문형: “안전관리”란 …을 말한다
DEFINITION = re.compile(r"[“\"](?P<term>[^”\"\n]{1,40})[”\"]\s*(?:이)?란")
# 정의 범위의 끝: 다음 호(1.)나 항(①)이 시작하는 줄. 목(가.)은 그 호의 정의에 포함한다
NEXT_ITEM = re.compile(r"^\s*(?:\d+\.|[\u2460-\u2473])")
# 용어 바로 뒤에 붙어도 용어를 쓴 것으로 보는 글자(조사, 하다). 그 밖의 한글이 붙으면
# "안전관리등급"처럼 다른 낱말로 보고 연결하지 않는다
PARTICLE_START = "은는이가을를의에와과도로으만까부란라처하"
# 가운뎃점은 문서 안에서도 여러 문자가 섞여 쓰인다(· ㆍ ･ ․ ‧)
MIDDLE_DOTS = "·ㆍ･․‧"


def term_regex(term: str) -> str:
    """용어를 찾는 정규식. 가운뎃점 문자 차이와 공백 수 차이는 같은 용어로 본다."""
    parts: list[str] = []
    for char in term:
        if char in MIDDLE_DOTS:
            parts.append(f"[{MIDDLE_DOTS}]")
        elif char.isspace():
            if not parts or parts[-1] != r"\s+":
                parts.append(r"\s+")
        else:
            parts.append(re.escape(char))
    return "".join(parts)
LOCUS = (r"제\s*(?P<article>\d+)\s*조(?:\s*의\s*(?P<branch>\d+))?"
         r"(?:\s*제\s*(?P<paragraph>\d+)\s*항)?(?:\s*제\s*(?P<item>\d+)\s*호)?"
         r"|제\s*(?P<rel_paragraph>\d+)\s*항(?:\s*제\s*(?P<rel_item>\d+)\s*호)?"
         r"|제\s*(?P<bare_item>\d+)\s*호")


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


def parse_supplement(scope: str) -> dict[str, str | None] | None:
    """부칙 scope의 출처. document가 None이면 이 문서 자신의 개정 부칙이다."""
    if not scope.startswith("부칙"):
        return None
    label = scope[len("부칙"):].strip()
    source = SUPPLEMENT_SOURCE.match(label)
    if not source:
        return {"document": label or None, "date": None}
    date = DATE.search(source.group("inside"))
    return {"document": source.group("document").strip() or None,
            "date": " ".join(date.group().split()) if date else None}


def build_address(chunk: dict) -> dict | None:
    path: list[str] = chunk.get("section_path") or []
    heading = path[-1] if path else None
    article = parse_article(heading) if heading else None
    scope = parse_scope(path, article)
    if scope is None:
        return None
    address: dict = {
        "scope": scope,
        "article": article,
        "paragraphs": find_paragraphs(chunk["text"], heading if article else None),
    }
    supplement = parse_supplement(scope)
    if supplement:
        address["supplement"] = supplement
    return address


def find_aliases(texts: list[str]) -> dict[str, str]:
    """문서 전체에서 법령 약칭 정의를 모은다. {"법": "공공기관의 운영에 관한 법률"}"""
    return {m.group("alias"): m.group("law") for text in texts for m in ALIAS_DEFINITION.finditer(text)}


def reference_pattern(aliases: list[str]) -> re.Pattern[str]:
    """[법령 표시] + (별표 | 장 | 조·항·호). 법령 표시가 붙으면 다른 법령의 조문이다."""
    alias_alt = "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True))
    prefix = (r"(?:「(?P<law>[^」\n]+)」\s*(?:\([^()\n]{0,40}\)\s*)?"  # 「법령명」(이하 …) 제N조
              r"|(?P<same_law>같은\s*법|동법)\s*"
              + (rf"|(?<![가-힣])(?P<alias>{alias_alt})\s*" if aliases else "")
              + r"|(?P<same_article>같은\s*조|동조)\s*"
              r"|(?P<supplement>부칙)\s*)?")
    target = (r"(?:(?P<appendix_kind>별표|별지)\s*(?:제\s*)?(?P<appendix>\d+)(?:\s*호)?(?:\s*서식)?"
              r"|제\s*(?P<chapter>\d+)\s*장"
              rf"|{LOCUS})")
    return re.compile(prefix + target)


def parse_cite(match: re.Match[str], aliases: dict[str, str]) -> dict:
    """원문에 적힌 그대로의 위치. 호까지 기록하고, 대상 연결은 resolve_reference가 정한다."""
    g = match.groupdict()
    cite: dict = {}
    if g["law"]:
        cite["law"] = g["law"].strip()
    elif g.get("alias"):
        cite["law"] = aliases[g["alias"]]
        cite["abbreviation"] = g["alias"]  # 원문에 적힌 약칭. embedding_text에서 원래 이름으로 바꾼다
    elif g["same_law"]:
        cite["same_law"] = g["same_law"]
    if g["same_article"]:
        cite["same_article"] = True
    if g["supplement"]:
        cite["supplement"] = True
    if g["appendix"]:
        cite["appendix"] = f"{g['appendix_kind']}{int(g['appendix'])}"
    elif g["chapter"]:
        cite["chapter"] = str(int(g["chapter"]))
    elif g["article"]:
        cite["article"] = f"{int(g['article'])}의{int(g['branch'])}" if g["branch"] else str(int(g["article"]))
    paragraph = g["paragraph"] or g["rel_paragraph"]
    item = g["item"] or g["rel_item"] or g["bare_item"]
    if paragraph:
        cite["paragraph"] = int(paragraph)
    if item:
        cite["item"] = int(item)
    return cite


def find_references(text: str, skip_until: int, pattern: re.Pattern[str],
                    aliases: dict[str, str]) -> list[dict]:
    """청크 text에서 참조 표현을 찾는다. skip_until 앞(청크 자신의 조 제목)은 참조가 아니다."""
    refs: list[dict] = []
    last_law: str | None = None
    previous: tuple[int, dict] | None = None  # (끝 위치, cite)
    for match in pattern.finditer(text):
        start = match.start() + len(match.group()) - len(match.group().lstrip())
        if start < skip_until:
            continue
        cite = parse_cite(match, aliases)
        has_prefix = any(k in cite for k in ("law", "same_law", "same_article", "supplement"))
        chained = bool(previous and not has_prefix and CHAIN_GAP.fullmatch(text[previous[0]:start]))
        bare_law = None if has_prefix or chained else BARE_LAW.search(text[max(0, start - 30):start])
        if bare_law:
            cite["law"] = bare_law.group(1)
        if chained and previous:
            # 연결어로 이어진 참조: 법령과 (항만 적힌 경우) 조를 앞 참조에서 물려받는다
            before = previous[1]
            for key in ("law", "same_article", "supplement"):
                if key in before:
                    cite[key] = before[key]
            if "article" not in cite and "paragraph" in cite and "article" in before:
                cite["article"] = before["article"]
            cite["chained"] = True
        same_law = cite.pop("same_law", None)
        if same_law:
            cite["law"] = last_law or "같은 법"
            if last_law:
                cite["abbreviation"] = same_law
        if "law" in cite:
            last_law = cite["law"]
        refs.append({"raw": text[start:match.end()], "start": start, "end": match.end(), "cite": cite})
        previous = (match.end(), cite)
    return refs


class LinkIndex:
    """주소 → 청크 ID. 같은 조가 여러 청크로 나뉘면 여러 개다."""

    def __init__(self, chunks: list[dict]) -> None:
        self.articles: dict[tuple[str, str], list[dict]] = defaultdict(list)
        self.scopes: dict[str, list[str]] = defaultdict(list)
        self.chapters: dict[str, list[str]] = defaultdict(list)
        for chunk in chunks:
            address = chunk.get("address")
            if not address:
                continue
            chunk_id = chunk.get("chunk_id")
            self.scopes[address["scope"]].append(chunk_id)
            if address["article"] is not None:
                self.articles[(address["scope"], address["article"])].append(chunk)
            if address["scope"] == "본칙":
                for heading in chunk.get("section_path") or []:
                    chapter = CHAPTER.match(heading)
                    if chapter:
                        self.chapters[str(int(chapter.group(1)))].append(chunk_id)
                        break


def resolve_reference(cite: dict, source: dict | None, index: LinkIndex) -> tuple[str, dict | None, list[str], str | None]:
    """(type, target, chunk_ids, 연결 실패 사유). 확정할 수 없으면 target은 None이다."""
    if "law" in cite:
        return "external", None, [], "external"
    if "appendix" in cite:
        ids = index.scopes.get(cite["appendix"], [])
        return "appendix", ({"scope": cite["appendix"]} if ids else None), ids, None if ids else "not_found"
    source_scope = source["scope"] if source else None
    if "chapter" in cite:
        ids = index.chapters.get(cite["chapter"], [])
        target = {"scope": "본칙", "chapter": cite["chapter"]} if ids else None
        return "internal", target, ids, None if ids else "not_found"

    article = cite.get("article")
    if article is None or cite.get("same_article"):
        # "제1항", "동조 제1항": 이 청크가 속한 조를 가리킨다
        if not source or source["article"] is None:
            return "internal", None, [], "no_context"
        scope, article = source_scope, source["article"]
    elif cite.get("supplement"):
        # "부칙 제2조"는 같은 부칙 안에서만 하나로 정해진다
        if not source_scope or not source_scope.startswith("부칙"):
            return "internal", None, [], "ambiguous_supplement"
        scope = source_scope
    else:
        # 부칙 조문의 "제N조"는 본칙 조문이다
        scope = "본칙"

    candidates = index.articles.get((scope, article), [])
    if not candidates:
        return "internal", None, [], "not_found"
    target: dict = {"scope": scope, "article": article}
    paragraph = cite.get("paragraph")
    if paragraph is not None:
        candidates = [c for c in candidates
                      if any(p["no"] == paragraph for p in c["address"]["paragraphs"])]
        if not candidates:
            # 부칙이 개정 전 항 번호를 가리키는 경우 등. 틀린 항을 넘기지 않는다
            return "internal", None, [], "paragraph_not_found"
        target["paragraph"] = paragraph
    return "internal", target, [c.get("chunk_id") for c in candidates], None


def annotate_references(chunks: list[dict]) -> dict[str, int]:
    stats: Counter[str] = Counter()
    aliases = find_aliases([c["text"] for c in chunks])
    pattern = reference_pattern(list(aliases))
    index = LinkIndex(chunks)
    for chunk in chunks:
        path: list[str] = chunk.get("section_path") or []
        heading = path[-1] if path else ""
        skip_until = len(heading) if heading and chunk["text"].startswith(heading) else 0
        address: dict | None = chunk.get("address")
        supplement = (address or {}).get("supplement")
        refs = find_references(chunk["text"], skip_until, pattern, aliases)
        for ref in refs:
            cite = ref["cite"]
            plain_article = "article" in cite and not any(
                k in cite for k in ("law", "supplement", "same_article"))
            if supplement and supplement["document"] and plain_article:
                # 다른 문서의 개정에 따른 부칙: 그 안의 "제N조"는 그 문서의 조문이다
                cite["law"] = supplement["document"]
            ref_type, target, chunk_ids, reason = resolve_reference(cite, address, index)
            ref.update(type=ref_type, target=target, chunk_ids=chunk_ids)
            if reason:
                ref["unresolved"] = reason
                stats[f"unresolved_{reason}"] += 1
            stats[f"ref_{ref_type}"] += 1
            if supplement and not (target and target.get("scope") == address["scope"]):
                # 부칙 밖을 가리키는 참조는 그 부칙이 만들어진 시점의 조문을 가리킨다.
                # 현재 본문과 같은지는 판단하지 않고 시점만 남긴다
                ref["as_of"] = supplement["date"]
                stats["as_of_refs"] += 1
        chunk["references"] = refs
        stats["references"] += len(refs)
        stats["expanded_abbreviations"] += expand_abbreviations(chunk)
    stats["aliases"] = len(aliases)
    return dict(stats)


def expand_abbreviations(chunk: dict) -> int:
    """embedding_text의 법령 약칭(법, 같은 법)을 「원래 이름」으로 바꾼다. 바꾼 개수를 돌려준다.

    text와 원문은 바꾸지 않는다. 항·참조의 위치와 원문 인용이 text 기준이기 때문이다.
    문자열 일괄 치환 대신 참조로 찾은 위치에서만 바꾸므로 정의문의 (이하 "법"이라 한다)는 그대로다.
    chunker가 만든 embedding_text에서 매번 다시 만들므로 여러 번 실행해도 결과가 같다.
    token_count는 바꾸기 전 값이다.
    """
    base = embedding_text(chunk.get("section_path") or [], chunk["text"])
    offset = len(base) - len(chunk["text"])  # base는 제목 경로 + text 이므로 text 위치에 이만큼 더한다
    expanded, count = base, 0
    for ref in sorted(chunk.get("references") or [], key=lambda r: r["start"], reverse=True):
        abbreviation = ref["cite"].get("abbreviation")
        if not abbreviation or not ref["raw"].startswith(abbreviation):
            continue
        start = offset + ref["start"]
        expanded = expanded[:start] + f"「{ref['cite']['law']}」" + expanded[start + len(abbreviation):]
        count += 1
    chunk["embedding_text"] = expanded
    return count


def find_definitions(text: str) -> list[dict]:
    """정의 문장과 그 범위(청크 text 기준). 범위는 정의가 있는 줄부터 다음 호·항 직전까지다."""
    found: list[dict] = []
    for match in DEFINITION.finditer(text):
        start = text.rfind("\n", 0, match.start()) + 1
        end = text.find("\n", match.end())
        end = len(text) if end < 0 else end
        while end < len(text):
            line_end = text.find("\n", end + 1)
            line_end = len(text) if line_end < 0 else line_end
            if NEXT_ITEM.match(text[end + 1:line_end]):
                break
            end = line_end
        found.append({"term": " ".join(match.group("term").split()), "start": start, "end": end})
    return found


def annotate_definitions(chunks: list[dict]) -> dict[str, int]:
    """defines(이 청크가 정의하는 용어)와 term_uses(이 청크가 쓰는 정의 용어)를 붙인다."""
    stats: Counter[str] = Counter()
    owners: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for chunk in chunks:
        chunk["defines"] = find_definitions(chunk["text"])
        for definition in chunk["defines"]:
            owners[definition["term"]].append((chunk, definition))
    # 같은 용어를 두 곳에서 정의하면 어느 정의를 붙일지 정할 수 없으므로 연결하지 않는다
    terms = {term: found[0] for term, found in owners.items() if len(found) == 1}
    stats["defined_terms"] = len(owners)
    stats["duplicate_terms"] = len(owners) - len(terms)
    if not terms:
        for chunk in chunks:
            chunk["term_uses"] = []
        return {k: v for k, v in stats.items() if v}
    # 긴 용어부터 맞춘다: "안전관리 중점기관"을 "안전관리"로 잘못 잇지 않기 위해서다
    ordered = sorted(terms, key=len, reverse=True)
    pattern = re.compile(r"(?<![가-힣])(?:"
                         + "|".join(f"(?P<t{i}>{term_regex(t)})" for i, t in enumerate(ordered)) + ")")
    for chunk in chunks:
        uses: dict[str, list[dict]] = {}
        text = chunk["text"]
        for match in pattern.finditer(text):
            term = ordered[int(match.lastgroup[1:])]  # 원문 표기가 달라도 정의된 표기로 모은다
            owner, definition = terms[term]
            if owner is chunk:
                continue
            following = text[match.end():match.end() + 1]
            if "가" <= following <= "힣" and following not in PARTICLE_START:
                stats["compound_skipped"] += 1
                continue
            uses.setdefault(term, []).append({"start": match.start(), "end": match.end()})
        chunk["term_uses"] = [
            {"term": term, "positions": positions, "chunk_id": terms[term][0].get("chunk_id"),
             "start": terms[term][1]["start"], "end": terms[term][1]["end"]}
            for term, positions in uses.items()]
        stats["term_uses"] += sum(len(p) for p in uses.values())
        stats["chunks_with_terms"] += bool(uses)
    return {k: v for k, v in stats.items() if v}


def annotate(chunks: list[dict]) -> dict[str, int]:
    """주소를 먼저 모두 붙인 뒤 참조를 해석한다. 참조 대상은 다른 청크의 주소이기 때문이다."""
    stats = annotate_addresses(chunks)
    stats.update(annotate_references(chunks))
    stats.update(annotate_definitions(chunks))
    return stats


def annotate_addresses(chunks: list[dict]) -> dict[str, int]:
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
