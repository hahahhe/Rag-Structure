import { describe, expect, it } from 'vitest'
import { splitCitations } from './citations'

const text = (value: string) => ({ type: 'text', text: value })
const cite = (number: number) => ({ type: 'cite', number })
const valid = new Set([1, 2, 3])

describe('splitCitations', () => {
  it('연속 인용과 쉼표 인용을 번호별로 나눈다', () => {
    expect(splitCitations('가[1][3]. 나[2, 1]', valid)).toEqual([
      text('가'), cite(1), cite(3), text('. 나'), cite(2), cite(1),
    ])
  })

  it('근거에 없는 번호는 글자로 남긴다', () => {
    expect(splitCitations('가[9] 나[1, 7]', valid)).toEqual([text('가[9] 나'), cite(1), text('[7]')])
  })

  it('인용이 없는 답과 숫자가 아닌 괄호는 그대로 둔다', () => {
    expect(splitCitations('[별표1] 참고', valid)).toEqual([text('[별표1] 참고')])
    expect(splitCitations('', valid)).toEqual([])
  })
})
