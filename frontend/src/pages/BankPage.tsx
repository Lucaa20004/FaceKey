import { useCallback, useState, type FormEvent } from 'react'
import { DebugResult } from '../components/DebugOverlay'
import { Button, ErrorText, Field, Page } from '../components/ui'
import { VerifyPanel } from '../components/VerifyPanel'
import { api, errorText, type Transfer } from '../lib/api'
import type { ResultMessage } from '../lib/stream'
import { formatCents, parseCents } from '../lib/text'

type View =
  | { name: 'form' }
  | { name: 'verify'; transfer: Transfer; faceAvailable: boolean }
  | { name: 'done'; transfer: Transfer; debug: ResultMessage['debug'] }

/** Recipient and amount, exactly as the server stored them. */
function Summary({ transfer }: { transfer: Transfer }) {
  return (
    <p className="border-y border-slate-700 py-4 text-lg">
      <span className="font-semibold tabular-nums">{formatCents(transfer.amount_cents)}</span> to{' '}
      <span className="font-semibold break-words">{transfer.recipient}</span>
      <span className="block text-sm text-slate-400">from the account of {transfer.username}</span>
    </p>
  )
}

/** Demo of a protected action: a transfer that needs a fresh FaceKey approval. */
export function BankPage({
  username,
  onUsername,
}: {
  username: string
  onUsername: (name: string) => void
}) {
  const [view, setView] = useState<View>({ name: 'form' })
  const [recipient, setRecipient] = useState('Greenfield Rentals')
  const [amount, setAmount] = useState('850.00')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  /** Store the transfer on the server, then ask the user to verify themselves. */
  const submit = async (event: FormEvent) => {
    event.preventDefault()
    const cents = parseCents(amount)
    if (cents === null) {
      setError('Enter the amount like 850 or 850.00.')
      return
    }
    setBusy(true)
    setError(null)
    try {
      const user = await api.getUser(username)
      const transfer = await api.createTransfer(username, recipient.trim(), cents)
      setView({ name: 'verify', transfer, faceAvailable: user.enrolled && user.can_use_face })
    } catch (e) {
      setError(errorText(e))
    } finally {
      setBusy(false)
    }
  }

  const transferId = view.name === 'verify' ? view.transfer.id : null

  /** Execute the transfer with the approval; the server decides whether it is valid. */
  const onApproved = useCallback(
    async (approval: string, result?: ResultMessage) => {
      if (transferId === null) return
      try {
        const transfer = await api.confirmTransfer(transferId, approval)
        setView({ name: 'done', transfer, debug: result?.debug })
      } catch (e) {
        setError(errorText(e))
        setView({ name: 'form' })
      }
    },
    [transferId],
  )

  return (
    <Page title="Demo bank">
      <p className="text-slate-400">A fictional bank. No real money is moved.</p>
      <ErrorText>{error}</ErrorText>

      {view.name === 'form' && (
        <form onSubmit={submit} className="space-y-4">
          <Field
            label="FaceKey username"
            value={username}
            onChange={(e) => onUsername(e.target.value)}
            autoComplete="off"
            maxLength={32}
            required
          />
          <Field
            label="Recipient"
            value={recipient}
            onChange={(e) => setRecipient(e.target.value)}
            maxLength={64}
            required
          />
          <Field
            label="Amount in euros"
            value={amount}
            onChange={(e) => setAmount(e.target.value)}
            inputMode="decimal"
            required
          />
          <Button type="submit" disabled={busy}>
            Confirm transfer
          </Button>
        </form>
      )}

      {view.name === 'verify' && (
        <>
          <Summary transfer={view.transfer} />
          <VerifyPanel
            username={view.transfer.username}
            transferId={view.transfer.id}
            faceAvailable={view.faceAvailable}
            onApproved={onApproved}
            onCancel={() => setView({ name: 'form' })}
          />
        </>
      )}

      {view.name === 'done' && (
        <>
          <p role="status" className="rounded-lg bg-emerald-950 px-4 py-3 text-lg text-emerald-100">
            Verified. The transfer is complete.
          </p>
          <Summary transfer={view.transfer} />
          <DebugResult debug={view.debug} />
          <Button onClick={() => setView({ name: 'form' })}>New transfer</Button>
        </>
      )}
    </Page>
  )
}
