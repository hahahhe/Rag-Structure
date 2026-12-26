import { useEffect, useRef } from 'react'
import type { AskResponse, SourceOut } from '../api/client'

// 화면에서 고른 근거. number가 null이면 답변만 고른 상태
export type Selection = { turnId: string; number: number | null }

function SourceBody({ source }: { source: SourceOut }) {
  return (
    <>
      <p className="meta">
        {source.document_name}
        <br />
        {source.heading}
      </p>
      <p className="chunk">{source.text}</p>
      <p className="meta">관련도 {source.score.toFixed(3)}</p>
    </>
  )
}

type Props = { response: AskResponse | null; selection: Selection | null }

export default function SourcePanel({ response, selection }: Props) {
  const focused = useRef<HTMLDivElement>(null)

  // selection은 누를 때마다 새 객체라서 같은 번호를 다시 눌러도 그 근거로 돌아간다.
  useEffect(() => {
    focused.current?.scrollIntoView({ block: 'nearest' })
  }, [selection])

  const cited = response?.sources.filter((s) => s.cited) ?? []
  const others = response?.sources.filter((s) => !s.cited) ?? []

  return (
    <aside className="sources" aria-label="근거">
      <h2>근거</h2>
      {response === null && <p className="meta">답변이 오면 여기에 근거가 표시됩니다.</p>}
      {cited.map((source) => {
        const active = source.number === selection?.number
        return (
          <div
            key={source.number}
            ref={active ? focused : undefined}
            className={active ? 'source active' : 'source'}
          >
            <p className="title">
              [{source.number}] {source.label}
            </p>
            <SourceBody source={source} />
          </div>
        )
      })}
      {others.length > 0 && (
        <>
          <p className="meta">
            {response?.no_answer ? '검색에서 참고한 근거' : '인용하지 않은 근거'} {others.length}개
          </p>
          {others.map((source) => (
            <details key={source.number}>
              <summary>
                [{source.number}] {source.label}
              </summary>
              <SourceBody source={source} />
            </details>
          ))}
        </>
      )}
    </aside>
  )
}
