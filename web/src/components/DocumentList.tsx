import { useEffect, useState } from 'react'
import { listDocuments, type DocumentOut } from '../api/client'
import { toggleDocument, type DocumentSelection } from '../selection'

type Loaded =
  | { status: 'pending' }
  | { status: 'done'; documents: DocumentOut[] }
  | { status: 'error'; message: string }

// 같은 이름의 개정본을 구별할 수 있게 등록 시각까지 보여준다.
const registeredAt = new Intl.DateTimeFormat('ko-KR', { dateStyle: 'short', timeStyle: 'short' })

type Props = { selected: DocumentSelection; onChange: (selected: DocumentSelection) => void }

export default function DocumentList({ selected, onChange }: Props) {
  const [state, setState] = useState<Loaded>({ status: 'pending' })
  const [attempt, setAttempt] = useState(0) // 바꾸면 목록을 다시 불러온다

  useEffect(() => {
    let stale = false
    listDocuments().then(
      (documents) => !stale && setState({ status: 'done', documents }),
      (error: Error) => !stale && setState({ status: 'error', message: error.message }),
    )
    return () => {
      stale = true
    }
  }, [attempt])

  const reload = () => {
    setState({ status: 'pending' })
    setAttempt((n) => n + 1)
  }

  return (
    <nav className="documents" aria-label="문서">
      <h2>문서</h2>
      <label>
        <input
          type="checkbox"
          checked={selected === null}
          onChange={(event) => onChange(event.target.checked ? null : [])}
        />
        전체 문서
      </label>
      {state.status === 'pending' && <p className="meta">불러오는 중…</p>}
      {state.status === 'error' && (
        <div role="alert" className="error">
          <p>{state.message}</p>
          <button type="button" onClick={reload}>
            다시 시도
          </button>
        </div>
      )}
      {state.status === 'done' && state.documents.length === 0 && (
        <p className="meta">적재된 문서가 없습니다.</p>
      )}
      {state.status === 'done' && (
        <ul>
          {state.documents.map((document) => (
            <li key={document.document_id}>
              <label>
                <input
                  type="checkbox"
                  // 전체 문서일 때는 검색되는 문서가 모두 선택된 것으로 보여주고 개별 조작은 막는다
                  checked={
                    document.searchable &&
                    (selected === null || selected.includes(document.document_id))
                  }
                  disabled={selected === null || !document.searchable}
                  onChange={() => onChange(toggleDocument(selected ?? [], document.document_id))}
                />
                <span>
                  <span className="name">{document.name}</span>
                  <span className="meta">
                    {registeredAt.format(new Date(document.registered_at))} · 청크{' '}
                    {document.chunk_count}개
                  </span>
                  {!document.searchable && (
                    <span className="warning">
                      현재 임베딩 모델의 벡터가 없어 검색할 수 없습니다
                    </span>
                  )}
                </span>
              </label>
            </li>
          ))}
        </ul>
      )}
    </nav>
  )
}
