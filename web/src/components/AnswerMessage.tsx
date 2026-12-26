import { useEffect, useState } from 'react'
import { splitCitations } from '../citations'
import type { Turn } from '../turns'

function Waiting() {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000)
    return () => clearInterval(timer)
  }, [])
  return <p className="meta">답변을 만드는 중… {seconds}초</p>
}

type Props = {
  turn: Turn
  busy: boolean
  selected: boolean
  onRetry: () => void
  onSelect: (number: number | null) => void // 근거 패널에 이 답변을 띄운다
}

export default function AnswerMessage({ turn, busy, selected, onRetry, onSelect }: Props) {
  if (turn.status === 'pending') return <Waiting />
  if (turn.status === 'error') {
    return (
      <div role="alert" className="error">
        <p>{turn.message}</p>
        <button type="button" onClick={onRetry} disabled={busy}>
          다시 시도
        </button>
      </div>
    )
  }
  const { answer, warnings, seconds, sources } = turn.response
  const segments = splitCitations(answer, new Set(sources.map((s) => s.number)))
  return (
    <div>
      <p className="answer">
        {segments.map((segment, i) =>
          segment.type === 'text' ? (
            segment.text
          ) : (
            <button
              key={i}
              type="button"
              className="cite"
              aria-label={`근거 ${segment.number} 보기`}
              onClick={() => onSelect(segment.number)}
            >
              {segment.number}
            </button>
          ),
        )}
      </p>
      {warnings.map((warning) => (
        <p key={warning} className="warning">
          경고: {warning}
        </p>
      ))}
      <p className="meta">
        검색 대상: {turn.documentIds === null ? '전체 문서' : `문서 ${turn.documentIds.length}개`} ·{' '}
        {seconds.total.toFixed(1)}초 ·{' '}
        <button type="button" className="link" aria-pressed={selected} onClick={() => onSelect(null)}>
          근거 {sources.length}개
        </button>
      </p>
    </div>
  )
}
