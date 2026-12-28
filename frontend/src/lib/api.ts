/** Types and calls for the backend's REST API (docs/SPEC.md §4.5). */

export type ActionId = string

export interface ActionInfo {
  id: ActionId
  instruction: string
}

export interface PublicConfig {
  pin_min_length: number
  challenge_length: number
  debug: boolean
}

export interface UserInfo {
  username: string
  enabled_actions: ActionId[]
  enrolled: boolean
  can_use_face: boolean
}

export interface Transfer {
  id: string
  username: string
  recipient: string
  amount_cents: number
  status: 'PENDING' | 'COMPLETED'
}

/** An error the backend reported (or `UNREACHABLE` if it did not answer properly). */
export class ApiError extends Error {
  readonly code: string
  readonly field: string | undefined

  /** Keep the machine-readable code and the invalid input field, if any. */
  constructor(code: string, message: string, field?: string) {
    super(message)
    this.code = code
    this.field = field
  }
}

/** Add the waiting time to a lockout message. */
export function withRetryTime(message: string, retryAfterS?: number): string {
  if (!retryAfterS) return message
  const minutes = Math.ceil(retryAfterS / 60)
  return `${message} (in about ${minutes} minute${minutes === 1 ? '' : 's'}).`
}

/** Send a request; returns the JSON answer or throws an ApiError. */
async function request<T>(
  method: string,
  path: string,
  body?: unknown,
  headers: Record<string, string> = {},
): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, {
      method,
      headers: body === undefined ? headers : { 'Content-Type': 'application/json', ...headers },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new ApiError('UNREACHABLE', 'The FaceKey backend cannot be reached. Is it running?')
  }
  if (response.status === 204) return undefined as T
  const data = await response.json().catch(() => null)
  if (response.ok && data !== null) return data as T
  if (typeof data?.code === 'string') {
    throw new ApiError(data.code, withRetryTime(data.message, data.retry_after_s), data.field)
  }
  throw new ApiError('UNREACHABLE', `The FaceKey backend did not answer (HTTP ${response.status}).`)
}

/** Text for any caught error. */
export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

const userPath = (username: string) => `/api/users/${encodeURIComponent(username)}`

export const api = {
  config: () => request<PublicConfig>('GET', '/api/config'),
  actions: () => request<ActionInfo[]>('GET', '/api/actions'),
  createUser: (username: string, pin: string, enabled_actions: ActionId[]) =>
    request<UserInfo>('POST', '/api/users', { username, pin, enabled_actions }),
  getUser: (username: string) => request<UserInfo>('GET', userPath(username)),
  deleteUser: (username: string, pin: string) =>
    request<void>('DELETE', userPath(username), undefined, { 'X-FaceKey-PIN': pin }),
  approveWithPin: (username: string, pin: string, transfer_id: string) =>
    request<{ accepted: boolean; approval: string }>('POST', '/api/auth/pin', {
      username,
      pin,
      transfer_id,
    }),
  createTransfer: (username: string, recipient: string, amount_cents: number) =>
    request<Transfer>('POST', '/api/bank/transfers', { username, recipient, amount_cents }),
  confirmTransfer: (id: string, approval: string) =>
    request<Transfer>('POST', `/api/bank/transfers/${encodeURIComponent(id)}/confirm`, {
      approval,
    }),
}
