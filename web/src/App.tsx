import { useState } from 'react'
import { ask } from './api/client'
import ChatPanel from './components/ChatPanel'
import SourcePanel, { type Selection } from './components/SourcePanel'
import { settle, type Turn } from './turns'

// 대화는 메모리에만 있어 새로고침하면 사라진다(저장은 2차 기능).
export default function App() {
  const [turns, setTurns] = useState<Turn[]>([])
  const [selection, setSelection] = useState<Selection | null>(null)
  const selected = turns.find((turn) => turn.id === selection?.turnId)

  const request = ({ id, question, documentIds }: Turn) => {
    ask({ question, document_ids: documentIds }).then(
      (response) => {
        setTurns((prev) => settle(prev, id, { status: 'done', response }))
        setSelection({ turnId: id, number: null }) // 새 답변의 근거를 바로 보여준다
      },
      (error: Error) =>
        setTurns((prev) => settle(prev, id, { status: 'error', message: error.message })),
    )
  }

  const send = (question: string) => {
    // 문서 선택은 3단계에서 붙인다. 지금은 항상 전체 문서.
    const turn: Turn = { id: crypto.randomUUID(), question, documentIds: null, status: 'pending' }
    setTurns((prev) => [...prev, turn])
    request(turn)
  }

  const retry = (turn: Turn) => {
    setTurns((prev) => settle(prev, turn.id, { status: 'pending' }))
    request(turn)
  }

  return (
    <main>
      <h1>Local Document RAG</h1>
      <div className="columns">
        <ChatPanel
          turns={turns}
          selectedId={selection?.turnId ?? null}
          onSelect={(turnId, number) => setSelection({ turnId, number })}
          onSend={send}
          onRetry={retry}
        />
        <SourcePanel
          key={selection?.turnId} // 다른 답변으로 바꾸면 스크롤과 접힘 상태를 처음으로 되돌린다
          response={selected?.status === 'done' ? selected.response : null}
          selection={selection}
        />
      </div>
    </main>
  )
}
