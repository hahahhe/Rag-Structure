// 질문 대상 문서 선택. null은 "전체 문서"(document_ids를 보내지 않음), 배열은 고른 문서만.
export type DocumentSelection = string[] | null

export function toggleDocument(selected: string[], id: string): string[] {
  return selected.includes(id) ? selected.filter((other) => other !== id) : [...selected, id]
}

// 보낼 수 없는 이유. 빈 배열은 API가 거부하므로 보내기 전에 알린다.
export function blockedReason(selected: DocumentSelection): string | null {
  return selected !== null && selected.length === 0 ? '질문할 문서를 하나 이상 고르세요' : null
}
