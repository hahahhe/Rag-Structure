# FAISS 적용
# embed - faiss - search - topk

import numpy as np
import faiss

class VectorStore:
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.documents: list[str] = []

    def add(self, documents: list[str], embeddings: np.ndarray) -> None:
        embeddings = embeddings.astype("float32") # float32 numpy 배열만 지원

        self.index.add(embeddings) # faiss는 벡터(+인덱스)만 저장
        self.documents.extend(documents) # 문서 따로 저장

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[tuple[str, float]]:
        query_embedding = query_embedding.astype("float32")
        query_embedding = query_embedding.reshape(1, -1) # (질문 개수, 차원 수)

        scores, indices = self.index.search(query_embedding, top_k)

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index == -1:
                continue

            document = self.documents[index]
            results.append((document, float(score)))

        return results

