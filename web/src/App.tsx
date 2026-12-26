import { useState } from 'react'
import { ask } from './api/client'
import ChatPanel from './components/ChatPanel'
import DocumentList from './components/DocumentList'
import SourcePanel, { type Selection } from './components/SourcePanel'
import { blockedReason, type DocumentSelection } from './selection'
import { settle, type Turn } from './turns'

// 대화는 메모리에만 있어 새로고침하면 사라진다(저장은 2차 기능).
export default function App() {
  const [turns, setTurns] = useState<Turn[]>([])
  const [selection, setSelection] = useState<Selection | null>(null)
  const [documentIds, setDocumentIds] = useState<DocumentSelection>(null)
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
    // 보낼 때의 선택을 대화에 남긴다. 다시 시도는 이 값을 그대로 쓴다.
    const turn: Turn = { id: crypto.randomUUID(), question, documentIds, status: 'pending' }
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
        <DocumentList selected={documentIds} onChange={setDocumentIds} />
        <ChatPanel
          blocked={blockedReason(documentIds)}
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
