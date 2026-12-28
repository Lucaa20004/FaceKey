import { useEffect, useRef, useState } from 'react'

/** Capture settings requested from the browser (see docs/SPEC.md §2). */
export const CAMERA_CONSTRAINTS: MediaStreamConstraints = {
  audio: false,
  video: {
    width: { ideal: 640 },
    height: { ideal: 480 },
    frameRate: { ideal: 15 },
    facingMode: 'user',
  },
}

export type CameraState =
  | { status: 'starting' }
  | { status: 'live'; width: number; height: number }
  | { status: 'error'; message: string }

/**
 * Attach the user's webcam to a <video> element.
 *
 * Frames stay in the browser's memory; nothing is recorded or stored.
 * The stream is stopped when the component unmounts.
 */
export function useCamera() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const [state, setState] = useState<CameraState>(() =>
    navigator.mediaDevices
      ? { status: 'starting' }
      : { status: 'error', message: 'not available on this page' },
  )

  useEffect(() => {
    let stream: MediaStream | null = null
    let cancelled = false

    if (!navigator.mediaDevices) return
    navigator.mediaDevices
      .getUserMedia(CAMERA_CONSTRAINTS)
      .then(async (s) => {
        if (cancelled) {
          s.getTracks().forEach((t) => t.stop())
          return
        }
        stream = s
        const video = videoRef.current
        if (!video) return
        video.srcObject = s
        await video.play()
        const { width = 0, height = 0 } = s.getVideoTracks()[0]?.getSettings() ?? {}
        setState({ status: 'live', width, height })
      })
      .catch((err: unknown) => {
        if (cancelled) return
        const message = err instanceof Error ? `${err.name}: ${err.message}` : String(err)
        setState({ status: 'error', message })
      })

    return () => {
      cancelled = true
      stream?.getTracks().forEach((t) => t.stop())
    }
  }, [])

  return { videoRef, state }
}
