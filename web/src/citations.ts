// 답변의 [번호]를 버튼으로 만들 조각으로 나눈다. 형식은 rag/answer.py의 CITATION과 같다: [1], [1][3], [1, 3]
export type Segment = { type: 'text'; text: string } | { type: 'cite'; number: number }

const CITATION = /\[(\d+(?:\s*,\s*\d+)*)\]/g

// 근거에 없는 번호(valid에 없음)는 누를 수 없게 글자로 남긴다.
export function splitCitations(answer: string, valid: ReadonlySet<number>): Segment[] {
  const segments: Segment[] = []
  const pushText = (text: string) => {
    if (!text) return
    const last = segments.at(-1)
    if (last?.type === 'text') last.text += text
    else segments.push({ type: 'text', text })
  }
  let end = 0
  for (const match of answer.matchAll(CITATION)) {
    pushText(answer.slice(end, match.index))
    for (const number of match[1].split(',').map(Number)) {
      if (valid.has(number)) segments.push({ type: 'cite', number })
      else pushText(`[${number}]`)
    }
    end = match.index + match[0].length
  }
  pushText(answer.slice(end))
  return segments
}
