import { useState } from 'react'
import { ask } from './api/client'
import ChatPanel from './components/ChatPanel'
import { settle, type Turn } from './turns'

// 대화는 메모리에만 있어 새로고침하면 사라진다(저장은 2차 기능).
export default function App() {
  const [turns, setTurns] = useState<Turn[]>([])

  const request = ({ id, question, documentIds }: Turn) => {
    ask({ question, document_ids: documentIds }).then(
      (response) => setTurns((prev) => settle(prev, id, { status: 'done', response })),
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
      <ChatPanel turns={turns} onSend={send} onRetry={retry} />
    </main>
  )
}
