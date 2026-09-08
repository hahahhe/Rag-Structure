# 청킹 - size, overlap

# Fixed
def chunk_text(text: str, chunk_size: int=500, overlap: int=100) -> list[str]:
    chunks = []

    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks

# Sentence-based
def chunk_by_sentence(text: str, max_length: int=500) -> list[str]:
    sentences = text.split(".")

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        sentence += "."

        if len(current_chunk) + len(sentence) <= max_length:
            current_chunk += " " + sentence
        else:
            chunks.append(current_chunk.strip())
            current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks

# Recursive
def chunk_by_recursive(text: str, chunk_size: int=500, separators: list[str] | None=None) -> list[str]:
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    if len(text) < chunk_size:
        return [text]

    if not separators:
        return[text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    separator = separators[0]
    if separator == "":
        return[text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

    parts = text.split(separator)

    chunks= []

    for part in parts:
        part = part.split()

        if not part:
            continue

        if len(part) <= chunk_size:
            chunks.append(part)
        else:
            smaller_chunks = chunk_by_recursive(part, chunk_size=chunk_size, separators=separators[1:])
            chunks.extend(smaller_chunks)

    return chunks

if __name__ == "__main__":
    text = "ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ가나다라마바사아자차카타파하"

    chunks = chunk_text(text, chunk_size=10, overlap=3)

    for chunk in chunks:
        print("--", chunk)