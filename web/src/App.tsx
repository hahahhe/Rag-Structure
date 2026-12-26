import { useEffect, useState } from 'react'
import { listDocuments, type DocumentOut } from './api/client'

type Loaded =
  | { status: 'pending' }
  | { status: 'done'; documents: DocumentOut[] }
  | { status: 'error'; message: string }

// 2-1: API 연결 확인용 화면. 2-2에서 채팅 화면으로 바꾼다.
export default function App() {
  const [state, setState] = useState<Loaded>({ status: 'pending' })

  useEffect(() => {
    listDocuments().then(
      (documents) => setState({ status: 'done', documents }),
      (error: Error) => setState({ status: 'error', message: error.message }),
    )
  }, [])

  return (
    <main>
      <h1>Local Document RAG</h1>
      {state.status === 'pending' && <p>문서 목록을 불러오는 중…</p>}
      {state.status === 'error' && <p role="alert">{state.message}</p>}
      {state.status === 'done' && (
        <ul>
          {state.documents.map((d) => (
            <li key={d.document_id}>
              {d.name} (청크 {d.chunk_count}개)
            </li>
          ))}
        </ul>
      )}
    </main>
  )
}
