import { describe, expect, it } from 'vitest'
import { isBusy, settle, type Turn } from './turns'

const pending = (id: string): Turn => ({ id, question: `q${id}`, documentIds: null, status: 'pending' })

describe('settle', () => {
  it('해당 대화만 바꾸고 질문은 유지한다', () => {
    const turns = settle([pending('1'), pending('2')], '2', { status: 'error', message: 'x' })
    expect(turns).toEqual([pending('1'), { ...pending('2'), status: 'error', message: 'x' }])
  })

  it('다시 시도하면 이전 오류 값이 남지 않는다', () => {
    const failed = settle([pending('1')], '1', { status: 'error', message: 'x' })
    expect(settle(failed, '1', { status: 'pending' })).toEqual([pending('1')])
  })
})

describe('isBusy', () => {
  it('대기 중인 대화가 있을 때만 참', () => {
    expect(isBusy([])).toBe(false)
    expect(isBusy([pending('1')])).toBe(true)
    expect(isBusy(settle([pending('1')], '1', { status: 'error', message: 'x' }))).toBe(false)
  })
})
