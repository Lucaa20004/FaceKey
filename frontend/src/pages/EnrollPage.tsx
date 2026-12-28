import { useCallback, useMemo, useState, type FormEvent } from 'react'
import { FaceSession } from '../components/FaceSession'
import { PrivacyNotice } from '../components/PrivacyNotice'
import { Button, ErrorText, Field, LinkButton, Page, PinField } from '../components/ui'
import type { FaceStreamState } from '../hooks/useFaceStream'
import { useLoad } from '../hooks/useLoad'
import { api, ApiError, errorText, type ActionId, type ActionInfo, type PublicConfig } from '../lib/api'
import type { EndMessage } from '../lib/stream'
import { failureText } from '../lib/text'

type Step = 'privacy' | 'account' | 'actions' | 'capture' | 'done'

const STEPS: { id: Step; label: string }[] = [
  { id: 'privacy', label: 'Privacy' },
  { id: 'account', label: 'Account' },
  { id: 'actions', label: 'Actions' },
  { id: 'capture', label: 'Your face' },
  { id: 'done', label: 'Done' },
]

/** What the wizard needs from the server before it can start. */
async function loadSetup(): Promise<{ config: PublicConfig; actions: ActionInfo[] }> {
  const [config, actions] = await Promise.all([api.config(), api.actions()])
  return { config, actions }
}

/** Where the user is in the wizard. */
function Steps({ current }: { current: Step }) {
  const index = STEPS.findIndex((s) => s.id === current)
  return (
    <ol className="flex flex-wrap gap-x-6 gap-y-2 text-sm">
      {STEPS.map((s, i) => (
        <li
          key={s.id}
          aria-current={i === index ? 'step' : undefined}
          className={i === index ? 'font-semibold text-sky-300' : i < index ? 'text-slate-200' : 'text-slate-500'}
        >
          {i + 1}. {s.label}
        </li>
      ))}
    </ol>
  )
}

/** Progress of the capture: first the relaxed face, then every action several times. */
function CaptureProgress({ stream, names }: { stream: FaceStreamState; names: Map<ActionId, string> }) {
  const { ready, status, repFailure } = stream
  if (!ready || !status) return null
  const actions = ready.actions ?? []
  const required = status.required ?? 1
  const completed = status.completed ?? 0
  const position = status.action ? actions.indexOf(status.action) : -1
  return (
    <div className="space-y-2">
      <p className="text-slate-200">
        {position < 0
          ? 'Capturing your relaxed face'
          : `Action ${position + 1} of ${actions.length}: ${names.get(actions[position]) ?? actions[position]}`}
        <span className="text-slate-400">
          {' '}
          ({completed} of {required}
          {position < 0 ? ' images' : ' repetitions'})
        </span>
      </p>
      <progress
        className="h-2 w-full accent-sky-400"
        value={Math.max(position, 0) * required + completed}
        max={position < 0 ? required : actions.length * required}
      />
      {repFailure && (
        <p className="text-amber-200">That one did not count. {failureText(repFailure)}</p>
      )}
    </div>
  )
}

/** Guided setup: privacy notice, account, choice of actions, capture. */
function Wizard({
  config,
  actions,
  username,
  onUsername,
}: {
  config: PublicConfig
  actions: ActionInfo[]
  username: string
  onUsername: (name: string) => void
}) {
  const [step, setStep] = useState<Step>('privacy')
  const [agreed, setAgreed] = useState(false)
  const [existing, setExisting] = useState(false)
  const [pin, setPin] = useState('')
  const [repeated, setRepeated] = useState('')
  const [chosen, setChosen] = useState<ReadonlySet<ActionId>>(() => new Set(actions.map((a) => a.id)))
  const [faceEnrolled, setFaceEnrolled] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  const names = useMemo(() => new Map(actions.map((a) => [a.id, a.instruction])), [actions])
  const start = useMemo(
    () => ({ username, pin, actions: actions.map((a) => a.id).filter((id) => chosen.has(id)) }),
    [username, pin, actions, chosen],
  )
  const enough = chosen.size >= config.challenge_length

  /** Go to a step without the previous step's error. */
  const goTo = (next: Step) => {
    setError(null)
    setStep(next)
  }

  /** Check the account form; the server checks everything again. */
  const submitAccount = (event: FormEvent) => {
    event.preventDefault()
    if (!existing && pin.length < config.pin_min_length) {
      setError(`The PIN needs at least ${config.pin_min_length} digits.`)
    } else if (!existing && pin !== repeated) {
      setError('The two PINs are different.')
    } else {
      goTo('actions')
    }
  }

  /** Create the account (once), then capture the face if enough actions are chosen. */
  const submitActions = async () => {
    setBusy(true)
    setError(null)
    try {
      if (!existing) {
        await api.createUser(username, pin, start.actions)
        setExisting(true) // from now on, going back must not create it again
      }
      setStep(enough ? 'capture' : 'done')
    } catch (e) {
      setError(errorText(e))
      if (e instanceof ApiError && (e.code === 'USERNAME_TAKEN' || e.field)) setStep('account')
    } finally {
      setBusy(false)
    }
  }

  /** The capture ended: finish, or go back to where the problem can be solved. */
  const onEnd = useCallback(
    (message: EndMessage) => {
      if (message.type === 'result' && message.success) {
        setFaceEnrolled(true)
        setPin('')
        setRepeated('')
        setError(null)
        setStep('done')
        return
      }
      if (message.type === 'error') {
        setError(message.message)
        setStep(message.code === 'WRONG_PIN' ? 'account' : 'actions')
        return
      }
      const name = names.get(message.action ?? '')
      setError(
        name
          ? `“${name}” did not work several times in a row. You can switch it off and start the capture again.`
          : 'We could not capture your relaxed face. Look straight at the camera in good light, alone in the picture, and start again.',
      )
      setStep('actions')
    },
    [names],
  )

  /** Switch one action on or off. */
  const toggle = (id: ActionId) => {
    const next = new Set(chosen)
    if (!next.delete(id)) next.add(id)
    setChosen(next)
  }

  return (
    <div className="space-y-6">
      <Steps current={step} />
      <ErrorText>{error}</ErrorText>

      {step === 'privacy' && (
        <>
          <PrivacyNotice />
          <p className="text-slate-300">
            You can delete your account and all its data at any time under “Account”.
          </p>
          <label className="flex items-start gap-3">
            <input
              type="checkbox"
              className="mt-1 size-4 accent-sky-400"
              checked={agreed}
              onChange={(e) => setAgreed(e.target.checked)}
            />
            I agree that this data is stored on this computer.
          </label>
          <Button disabled={!agreed} onClick={() => goTo('account')}>
            Continue
          </Button>
        </>
      )}

      {step === 'account' && (
        <form onSubmit={submitAccount} className="space-y-4">
          <label className="flex items-center gap-3">
            <input
              type="checkbox"
              className="size-4 accent-sky-400"
              checked={existing}
              onChange={(e) => setExisting(e.target.checked)}
            />
            I already have an account and want to capture my face again
          </label>
          <Field
            label="Username"
            hint={existing ? undefined : '3 to 32 letters, digits, dots, dashes or underscores'}
            value={username}
            onChange={(e) => onUsername(e.target.value)}
            autoComplete="off"
            maxLength={32}
            required
          />
          <PinField
            label="PIN"
            hint={
              existing
                ? undefined
                : `At least ${config.pin_min_length} digits. It works whenever the face check does not.`
            }
            value={pin}
            onChange={setPin}
          />
          {!existing && <PinField label="Repeat PIN" value={repeated} onChange={setRepeated} />}
          <Button type="submit">Continue</Button>
        </form>
      )}

      {step === 'actions' && (
        <>
          <fieldset className="space-y-3">
            <legend className="mb-3 text-slate-300">
              Switch off every action that you cannot perform comfortably. The face check needs at
              least {config.challenge_length}.
            </legend>
            {actions.map((a) => (
              <label key={a.id} className="flex items-center gap-3 text-lg">
                <input
                  type="checkbox"
                  className="size-5 accent-sky-400"
                  checked={chosen.has(a.id)}
                  onChange={() => toggle(a.id)}
                />
                {a.instruction}
              </label>
            ))}
          </fieldset>
          <p className="text-slate-300">
            {enough
              ? 'Next, the camera captures your relaxed face. Then you perform each action several times: follow the instruction, then relax again.'
              : existing
                ? `Choose at least ${config.challenge_length} actions to capture your face.`
                : 'With fewer actions the account works with the PIN only.'}
          </p>
          <div className="flex flex-wrap gap-3">
            <Button onClick={submitActions} disabled={busy || (existing && !enough)}>
              {enough ? 'Start camera' : 'Create account with PIN only'}
            </Button>
            <Button secondary onClick={() => goTo('account')}>
              Back
            </Button>
          </div>
        </>
      )}

      {step === 'capture' && (
        <>
          <FaceSession path="/ws/enroll" start={start} onEnd={onEnd}>
            {(stream) => <CaptureProgress stream={stream} names={names} />}
          </FaceSession>
          <Button secondary onClick={() => goTo('actions')}>
            Stop
          </Button>
        </>
      )}

      {step === 'done' && (
        <>
          <p className="text-lg">
            {faceEnrolled
              ? `FaceKey is ready, ${username}. You can now confirm transfers with your face.`
              : `The account ${username} is ready. It uses the PIN only.`}
          </p>
          <LinkButton href="#/bank">Try it in the demo bank</LinkButton>
        </>
      )}
    </div>
  )
}

/** Enrollment page: loads what the wizard needs, then shows it. */
export function EnrollPage(props: { username: string; onUsername: (name: string) => void }) {
  const setup = useLoad(loadSetup)
  return (
    <Page title="Set up FaceKey">
      <ErrorText>{setup.error}</ErrorText>
      {setup.data && <Wizard {...setup.data} {...props} />}
    </Page>
  )
}
