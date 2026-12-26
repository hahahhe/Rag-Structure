import { useEffect, useState } from 'react'
import type { Turn } from '../turns'

function Waiting() {
  const [seconds, setSeconds] = useState(0)
  useEffect(() => {
    const timer = setInterval(() => setSeconds((s) => s + 1), 1000)
    return () => clearInterval(timer)
  }, [])
  return <p className="meta">답변을 만드는 중… {seconds}초</p>
}

type Props = { turn: Turn; busy: boolean; onRetry: () => void }

export default function AnswerMessage({ turn, busy, onRetry }: Props) {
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
  const { answer, warnings, seconds } = turn.response
  return (
    <div>
      <p className="answer">{answer}</p>
      {warnings.map((warning) => (
        <p key={warning} className="warning">
          경고: {warning}
        </p>
      ))}
      <p className="meta">
        검색 대상: {turn.documentIds === null ? '전체 문서' : `문서 ${turn.documentIds.length}개`} ·{' '}
        {seconds.total.toFixed(1)}초
      </p>
    </div>
  )
}
