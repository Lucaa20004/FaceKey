import { useEffect, useState, type RefObject } from 'react'
import {
  openFaceStream,
  type EndMessage,
  type ReadyMessage,
  type StatusMessage,
} from '../lib/stream'

export interface FaceStreamState {
  ready: ReadyMessage | null
  status: StatusMessage | null
  /** The last instruction to perform an action, exactly as the server sent it. */
  prompt: string | null
  /** Why the last repetition failed; cleared when the next prompt appears. */
  repFailure: string | null
}

const INITIAL: FaceStreamState = { ready: null, status: null, prompt: null, repFailure: null }

/**
 * Run one enrollment or authentication session while the component is mounted.
 *
 * Starts as soon as the camera is live. `startJson` is the start message as JSON text and
 * `onEnd` must be a stable function; changing either would start a new session.
 */
export function useFaceStream(
  path: string,
  startJson: string,
  videoRef: RefObject<HTMLVideoElement | null>,
  cameraLive: boolean,
  onEnd: (message: EndMessage) => void,
): FaceStreamState {
  const [state, setState] = useState<FaceStreamState>(INITIAL)

  useEffect(() => {
    const video = videoRef.current
    if (!cameraLive || !video) return
    return openFaceStream(
      path,
      JSON.parse(startJson) as object,
      video,
      (message) =>
        setState((old) => {
          if (message.type === 'ready') return { ...INITIAL, ready: message }
          const kept = message.prompt_started ? null : old.repFailure
          return {
            ...old,
            status: message,
            prompt: message.prompt_started ? message.message : old.prompt,
            repFailure: message.rep_failure ?? kept,
          }
        }),
      onEnd,
    )
  }, [path, startJson, videoRef, cameraLive, onEnd])

  return state
}
