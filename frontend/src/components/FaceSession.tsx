import type { ReactNode } from 'react'
import { useCamera } from '../hooks/useCamera'
import { useFaceStream, type FaceStreamState } from '../hooks/useFaceStream'
import type { EndMessage } from '../lib/stream'
import { DebugOverlay } from './DebugOverlay'
import { ErrorText } from './ui'

/** The large instruction to show at this moment. */
function instruction(cameraLive: boolean, stream: FaceStreamState): string {
  if (!cameraLive) return 'Starting camera…'
  if (!stream.ready) return 'Preparing the face check…'
  return stream.status?.message ?? 'Look at the camera'
}

/**
 * Camera preview with large instructions for one enrollment or authentication session.
 *
 * Mount it to start, unmount it to stop; use a new `key` to try again. `start` must stay
 * the same and `onEnd` must be stable while it is mounted.
 */
export function FaceSession({
  path,
  start,
  onEnd,
  children,
}: {
  path: '/ws/enroll' | '/ws/auth'
  start: object
  onEnd: (message: EndMessage) => void
  /** Progress display below the video. */
  children: (stream: FaceStreamState) => ReactNode
}) {
  const { videoRef, state: camera } = useCamera()
  const live = camera.status === 'live'
  const stream = useFaceStream(path, JSON.stringify(start), videoRef, live, onEnd)
  const { status } = stream
  // The instruction stays on screen until the server shows something else.
  const acting = status !== null && status.message === stream.prompt

  if (camera.status === 'error') {
    return (
      <ErrorText>
        The camera cannot be used ({camera.message}). Allow camera access for this page and close
        other programs that use it.
      </ErrorText>
    )
  }
  return (
    <div className="space-y-4">
      <div className="relative aspect-[4/3] overflow-hidden rounded-xl bg-black">
        {/* Mirrored for display only; the backend receives unmirrored frames. */}
        <video ref={videoRef} className="h-full w-full -scale-x-100 object-cover" playsInline muted />
        <p
          aria-live="assertive"
          className={`absolute inset-x-0 bottom-0 px-4 py-5 text-center text-3xl font-semibold sm:text-4xl ${acting ? 'bg-sky-400 text-slate-950' : 'bg-slate-950/80 text-slate-100'}`}
        >
          {instruction(live, stream)}
        </p>
      </div>
      {children(stream)}
      {status?.scores !== undefined && (
        <DebugOverlay state={status.state ?? status.phase ?? ''} scores={status.scores} />
      )}
    </div>
  )
}
