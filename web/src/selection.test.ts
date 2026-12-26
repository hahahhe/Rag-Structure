import { describe, expect, it } from 'vitest'
import { blockedReason, toggleDocument } from './selection'

describe('toggleDocument', () => {
  it('없으면 넣고 있으면 뺀다', () => {
    expect(toggleDocument(['a'], 'b')).toEqual(['a', 'b'])
    expect(toggleDocument(['a', 'b'], 'a')).toEqual(['b'])
  })
})

describe('blockedReason', () => {
  it('아무 문서도 고르지 않았을 때만 막는다', () => {
    expect(blockedReason(null)).toBeNull()
    expect(blockedReason(['a'])).toBeNull()
    expect(blockedReason([])).not.toBeNull()
  })
})
