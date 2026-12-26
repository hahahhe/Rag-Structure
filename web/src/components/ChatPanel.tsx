import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from 'react'
import { isBusy, MAX_QUESTION_CHARS, type Turn } from '../turns'
import AnswerMessage from './AnswerMessage'

type Props = {
  turns: Turn[]
  blocked: string | null // 보낼 수 없는 이유(문서를 고르지 않음 등)
  selectedId: string | null
  onSelect: (turnId: string, number: number | null) => void
  onSend: (question: string) => void
  onRetry: (turn: Turn) => void
}

export default function ChatPanel({ turns, blocked, selectedId, onSelect, onSend, onRetry }: Props) {
  const [draft, setDraft] = useState('')
  const [tried, setTried] = useState(false) // 막힌 상태에서 보내려 했는지
  const end = useRef<HTMLDivElement>(null)
  const busy = isBusy(turns)
  const canSend = !busy && draft.trim() !== ''

  useEffect(() => {
    end.current?.scrollIntoView({ block: 'end' })
  }, [turns])

  const submit = (event?: FormEvent) => {
    event?.preventDefault()
    if (!canSend) return
    if (blocked) {
      setTried(true) // 입력한 질문은 남긴다
      return
    }
    setTried(false)
    onSend(draft.trim())
    setDraft('')
  }

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    // isComposing: 한글을 조합하는 중의 Enter는 글자 확정이므로 보내지 않는다.
    if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing) return
    event.preventDefault()
    submit()
  }

  return (
    <section className="chat" aria-label="대화">
      <div className="turns">
        {turns.length === 0 && <p className="meta">문서에 대해 질문해 보세요.</p>}
        {turns.map((turn) => (
          <article key={turn.id}>
            <p className="question">{turn.question}</p>
            <AnswerMessage
              turn={turn}
              busy={busy}
              selected={turn.id === selectedId}
              onRetry={() => onRetry(turn)}
              onSelect={(number) => onSelect(turn.id, number)}
            />
          </article>
        ))}
        <div ref={end} />
      </div>
      <form onSubmit={submit}>
        <p className="meta">질문마다 따로 답합니다. 이전 대화는 반영되지 않습니다.</p>
        {tried && blocked && (
          <p role="alert" className="warning">
            {blocked}
          </p>
        )}
        <textarea
          aria-label="질문"
          placeholder="질문 입력 (Enter 전송, Shift+Enter 줄바꿈)"
          rows={3}
          maxLength={MAX_QUESTION_CHARS}
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          onKeyDown={onKeyDown}
        />
        <div className="send">
          <span className="meta">
            {draft.length} / {MAX_QUESTION_CHARS}
          </span>
          <button type="submit" disabled={!canSend}>
            보내기
          </button>
        </div>
      </form>
    </section>
  )
}
