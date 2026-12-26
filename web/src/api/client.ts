// API 호출. 타입은 schema.d.ts(FastAPI 명세에서 생성)를 쓰고 손으로 다시 적지 않는다.
import type { components } from './schema'

type Schemas = components['schemas']
export type DocumentOut = Schemas['DocumentOut']
export type AskRequest = Schemas['AskRequest']
export type AskResponse = Schemas['AskResponse']
export type SourceOut = Schemas['SourceOut']

const UNREACHABLE = 'API 서버에 연결할 수 없습니다'

export class ApiError extends Error {
  readonly status: number // 응답을 받지 못하면 0

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

// FastAPI의 detail: 직접 던진 오류는 문자열, 입력 검증 오류(422)는 [{ msg }] 배열
export function errorMessage(status: number, body: unknown): string {
  const detail = (body as { detail?: unknown } | null)?.detail
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) return detail.map((d: { msg?: string }) => d.msg ?? '').join(', ')
  // JSON이 아닌 오류 응답: API 서버가 꺼져 있으면 Vite 프록시가 본문 없이 5xx를 돌려준다
  return body === null ? UNREACHABLE : `요청에 실패했습니다 (${status})`
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch {
    throw new ApiError(0, UNREACHABLE)
  }
  const body: unknown = await response.json().catch(() => null)
  if (!response.ok || body === null) throw new ApiError(response.status, errorMessage(response.status, body))
  return body as T
}

export const listDocuments = (): Promise<DocumentOut[]> => request('/api/documents')

export const ask = (payload: AskRequest): Promise<AskResponse> =>
  request('/api/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  })
