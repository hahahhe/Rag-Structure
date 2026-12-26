import { afterEach, describe, expect, it, vi } from 'vitest'
import { ApiError, ask, errorMessage, listDocuments } from './client'

const reply = (status: number, body: string) =>
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(body, { status })))

afterEach(() => vi.unstubAllGlobals())

describe('errorMessage', () => {
  it('문자열과 422 배열을 읽는다', () => {
    expect(errorMessage(404, { detail: '없는 문서입니다' })).toBe('없는 문서입니다')
    expect(errorMessage(422, { detail: [{ msg: 'a' }, { msg: 'b' }] })).toBe('a, b')
  })
})

describe('request', () => {
  it('성공 응답을 돌려준다', async () => {
    reply(200, '[]')
    await expect(listDocuments()).resolves.toEqual([])
  })

  it('오류 응답은 상태와 메시지를 담아 던진다', async () => {
    reply(503, '{"detail":"Ollama를 호출할 수 없습니다"}')
    await expect(ask({ question: 'q' })).rejects.toEqual(new ApiError(503, 'Ollama를 호출할 수 없습니다'))
  })

  it('본문 없는 5xx와 연결 실패는 서버 연결 오류로 알린다', async () => {
    reply(500, '')
    await expect(listDocuments()).rejects.toThrow('API 서버에 연결할 수 없습니다')
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('failed')))
    await expect(listDocuments()).rejects.toMatchObject({ status: 0 })
  })
})
