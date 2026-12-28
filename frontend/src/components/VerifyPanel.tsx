import { useCallback, useMemo, useState, type FormEvent } from 'react'
import { api, errorText, withRetryTime } from '../lib/api'
import type { EndMessage, ResultMessage } from '../lib/stream'
import type { FaceStreamState } from '../hooks/useFaceStream'
import { failureText } from '../lib/text'
import { Countdown } from './Countdown'
import { DebugResult } from './DebugOverlay'
import { FaceSession } from './FaceSession'
import { Button, ErrorText, PinField } from './ui'

/** One bar per challenge step, plus the time left. */
function ChallengeProgress({ stream }: { stream: FaceStreamState }) {
  const { ready, status } = stream
  if (!ready) return null
  const total = ready.steps ?? 0
  const current = status?.step ?? 0
  const window = ready.step_window_s
  return (
    <div className="space-y-4">
      <div>
        <p className="mb-1 text-sm text-slate-300">
          Step {Math.min(current + 1, total)} of {total}
        </p>
        <div className="flex gap-2" aria-hidden>
          {Array.from({ length: total }, (_, i) => (
            <span
              key={i}
              className={`h-2 flex-1 rounded-full ${i < current ? 'bg-emerald-400' : i === current ? 'bg-sky-400' : 'bg-slate-700'}`}
            />
          ))}
        </div>
      </div>
      {window && status?.state === 'ACTION' && (
        <Countdown key={current} seconds={window} label="Time for this step" />
      )}
      {ready.expires_in_s && <Countdown seconds={ready.expires_in_s} label="Time left" />}
    </div>
  )
}

/** Why a face check did not succeed. */
function FaceFailure({ end }: { end: EndMessage }) {
  if (end.type === 'error') return <ErrorText>{end.message}</ErrorText>
  const locked = Boolean(end.locked_for_s)
  return (
    <div className="space-y-4">
      <ErrorText>
        <strong className="block text-lg">Verification failed</strong>
        {failureText(end.challenge_failure)}
        {locked && (
          <span className="block">
            {withRetryTime('Too many failed attempts. The face check works again', end.locked_for_s)}
          </span>
        )}
      </ErrorText>
      <DebugResult debug={end.debug} />
    </div>
  )
}

/** PIN instead of the face check. */
function PinForm(props: {
  username: string
  transferId: string
  onApproved: (approval: string) => void
}) {
  const [pin, setPin] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  /** Let the server check the PIN. */
  const submit = async (event: FormEvent) => {
    event.preventDefault()
    setBusy(true)
    setError(null)
    try {
      const answer = await api.approveWithPin(props.username, pin, props.transferId)
      props.onApproved(answer.approval)
    } catch (e) {
      setError(errorText(e))
      setPin('')
      setBusy(false)
    }
  }

  return (
    <form onSubmit={submit} className="space-y-4">
      <PinField label="PIN" value={pin} onChange={setPin} />
      <ErrorText>{error}</ErrorText>
      <Button type="submit" disabled={busy || !pin}>
        Confirm with PIN
      </Button>
    </form>
  )
}

/**
 * Authentication screen: random challenge, or the PIN as fallback.
 *
 * `onApproved` receives the server's approval, which only the server can check.
 */
export function VerifyPanel({
  username,
  transferId,
  faceAvailable,
  onApproved,
  onCancel,
}: {
  username: string
  transferId: string
  faceAvailable: boolean
  onApproved: (approval: string, result?: ResultMessage) => void
  onCancel: () => void
}) {
  const [usePin, setUsePin] = useState(!faceAvailable)
  const [attempt, setAttempt] = useState(0)
  const [failed, setFailed] = useState<EndMessage | null>(null)
  const start = useMemo(() => ({ username, transfer_id: transferId }), [username, transferId])

  const onEnd = useCallback(
    (message: EndMessage) => {
      if (message.type === 'result' && message.accepted && message.approval) {
        onApproved(message.approval, message)
      } else {
        setFailed(message)
      }
    },
    [onApproved],
  )

  /** Start a new challenge. */
  const retry = () => {
    setFailed(null)
    setAttempt(attempt + 1)
  }

  if (usePin) {
    return (
      <div className="space-y-4">
        {!faceAvailable && (
          <p className="text-slate-300">This account has no face enrolled, so please use the PIN.</p>
        )}
        <PinForm username={username} transferId={transferId} onApproved={onApproved} />
        <Button secondary onClick={onCancel}>
          Cancel
        </Button>
      </div>
    )
  }
  const canRetry =
    failed !== null &&
    !(failed.type === 'result' && failed.locked_for_s) &&
    !(failed.type === 'error' && failed.code === 'LOCKED')
  return (
    <div className="space-y-6">
      {failed ? (
        <FaceFailure end={failed} />
      ) : (
        <FaceSession key={attempt} path="/ws/auth" start={start} onEnd={onEnd}>
          {(stream) => <ChallengeProgress stream={stream} />}
        </FaceSession>
      )}
      <div className="flex flex-wrap gap-3">
        {canRetry && <Button onClick={retry}>Try again</Button>}
        <Button secondary onClick={() => setUsePin(true)}>
          Use PIN instead
        </Button>
        <Button secondary onClick={onCancel}>
          Cancel
        </Button>
      </div>
      {!failed && (
        <p className="text-sm text-slate-400">
          Leaving after the first instruction counts as a failed attempt.
        </p>
      )}
    </div>
  )
}
