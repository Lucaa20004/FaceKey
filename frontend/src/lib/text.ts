/** Texts and formatting shared by several pages. */

const FAILURES: Record<string, string> = {
  EXPIRED: 'The time ran out.',
  FRAME_GAP: 'The camera stream stalled. Keep this tab in front.',
  MULTIPLE_FACES: 'More than one face was visible.',
  FACE_LOST: 'Your face left the picture.',
  IDENTITY_MISMATCH: 'The face did not match the enrolled one.',
  IDENTITY_NOT_CHECKED: 'The camera stream was too slow to check your identity.',
  NO_NEUTRAL: 'Your face did not relax in time.',
  TOO_FAST: 'The movement started before you could have read the instruction.',
  WRONG_ACTION: 'A different movement was detected.',
  NOT_SPECIFIC: 'Other movements were detected at the same time.',
  TIMEOUT: 'The movement was not detected in time.',
}

/** Explain why a challenge or a repetition failed. */
export function failureText(reason: string | null | undefined): string {
  return FAILURES[reason ?? ''] ?? 'We could not confirm that it is you.'
}

/** Turn "12.5" or "12,50" into 1250 cents; null if it is not an amount. */
export function parseCents(text: string): number | null {
  const match = /^(\d{1,9})(?:[.,](\d{1,2}))?$/.exec(text.trim())
  if (!match) return null
  return Number(match[1]) * 100 + Number((match[2] ?? '').padEnd(2, '0'))
}

/** Format cents as euros. */
export function formatCents(cents: number): string {
  return (cents / 100).toLocaleString('en-IE', { style: 'currency', currency: 'EUR' })
}
