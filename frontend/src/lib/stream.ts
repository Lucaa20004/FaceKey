/** Messages and connection of `/ws/enroll` and `/ws/auth`: frames out, instructions in. */

import { withRetryTime, type ActionId } from './api'

/** Action scores 0..1; only sent when the backend runs in debug mode. */
export type Scores = Record<ActionId, number>

/** First answer: the models are loaded and frames may be sent. */
export interface ReadyMessage {
  type: 'ready'
  actions?: ActionId[]
  steps?: number
  expires_in_s?: number
  step_window_s?: number | null
}

/** Sent after every analyzed frame. Enrollment sets `phase`, authentication `state`. */
export interface StatusMessage {
  type: 'status'
  message: string
  prompt_started: boolean
  scores?: Scores | null
  phase?: string
  action?: ActionId | null
  completed?: number
  required?: number
  rep_failure?: string | null
  state?: string
  step?: number
  steps?: number
}

/** Final answer. Enrollment sets `success`, authentication `accepted`. */
export interface ResultMessage {
  type: 'result'
  message: string
  success?: boolean
  failure?: string | null
  action?: ActionId | null
  accepted?: boolean
  reason?: string | null
  challenge_failure?: string | null
  locked_for_s?: number
  approval?: string
  debug?: Record<string, unknown>
}

/** The session could not run (lockout, wrong PIN, lost connection, ...). */
export interface ErrorMessage {
  type: 'error'
  code: string
  message: string
  retry_after_s?: number
}

export type EndMessage = ResultMessage | ErrorMessage
type ServerMessage = ReadyMessage | StatusMessage | EndMessage

const FPS = 15
const MAX_WIDTH = 640
const JPEG_QUALITY = 0.85

/**
 * Send the video's frames as JPEG until the returned function is called.
 *
 * Frames are skipped, never queued, while the previous one is still being sent. They are
 * taken from the video itself, so they are not mirrored like the preview.
 */
function pumpFrames(ws: WebSocket, video: HTMLVideoElement): () => void {
  const canvas = document.createElement('canvas')
  const context = canvas.getContext('2d')
  let encoding = false
  const timer = window.setInterval(() => {
    if (!context || encoding || ws.bufferedAmount > 0 || !video.videoWidth) return
    const scale = Math.min(1, MAX_WIDTH / video.videoWidth)
    canvas.width = Math.round(video.videoWidth * scale)
    canvas.height = Math.round(video.videoHeight * scale)
    context.drawImage(video, 0, 0, canvas.width, canvas.height)
    encoding = true
    canvas.toBlob(
      (blob) => {
        encoding = false
        if (blob && ws.readyState === WebSocket.OPEN) ws.send(blob)
      },
      'image/jpeg',
      JPEG_QUALITY,
    )
  }, 1000 / FPS)
  return () => window.clearInterval(timer)
}

/**
 * Run one session. `onEnd` is called exactly once, unless the caller closes it first.
 *
 * Returns a function that closes the session.
 */
export function openFaceStream(
  path: string,
  start: object,
  video: HTMLVideoElement,
  onProgress: (message: ReadyMessage | StatusMessage) => void,
  onEnd: (message: EndMessage) => void,
): () => void {
  const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws'
  const ws = new WebSocket(`${scheme}://${window.location.host}${path}`)
  let stopFrames = () => {}
  let ended = false

  /** Stop sending and report the end, once. */
  const end = (message?: EndMessage) => {
    if (ended) return
    ended = true
    stopFrames()
    ws.close()
    if (message) onEnd(message)
  }

  ws.onopen = () => ws.send(JSON.stringify({ type: 'start', ...start }))
  ws.onmessage = (event: MessageEvent<string>) => {
    if (ended) return
    const message = JSON.parse(event.data) as ServerMessage
    if (message.type === 'error') {
      end({ ...message, message: withRetryTime(message.message, message.retry_after_s) })
    } else if (message.type === 'result') {
      end(message)
    } else {
      if (message.type === 'ready') stopFrames = pumpFrames(ws, video)
      onProgress(message)
    }
  }
  ws.onclose = () =>
    end({
      type: 'error',
      code: 'CONNECTION_LOST',
      message: 'The connection to the FaceKey backend was lost.',
    })
  return () => end()
}
