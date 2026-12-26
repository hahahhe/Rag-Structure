// 대화 한 건의 상태. 상태별로 가진 값이 달라 "대기 중인데 답이 있는" 조합은 타입에서 막힌다.
import type { AskResponse } from './api/client'

export const MAX_QUESTION_CHARS = 1000 // api/schemas.py의 MAX_QUESTION_CHARS와 같은 값

export type TurnResult =
  | { status: 'pending' }
  | { status: 'done'; response: AskResponse }
  | { status: 'error'; message: string }

export type Turn = {
  id: string
  question: string
  documentIds: string[] | null // null이면 전체 문서
} & TurnResult

export function settle(turns: Turn[], id: string, result: TurnResult): Turn[] {
  return turns.map((turn) =>
    turn.id === id
      ? { id, question: turn.question, documentIds: turn.documentIds, ...result }
      : turn,
  )
}

// 서버가 질문을 하나씩 처리하므로 답을 기다리는 동안에는 더 보내지 않는다.
export const isBusy = (turns: Turn[]): boolean => turns.some((turn) => turn.status === 'pending')
