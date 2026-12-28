import { useState, type FormEvent } from 'react'
import { PrivacyNotice } from '../components/PrivacyNotice'
import { Button, ErrorText, Field, Page, PinField } from '../components/ui'
import { api, errorText } from '../lib/api'

/** What is stored about a user, and how to delete all of it. */
export function AccountPage({
  username,
  onUsername,
}: {
  username: string
  onUsername: (name: string) => void
}) {
  const [pin, setPin] = useState('')
  const [error, setError] = useState<string | null>(null)
  const [deleted, setDeleted] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  /** Delete the account; the server checks the PIN. */
  const submit = async (event: FormEvent) => {
    event.preventDefault()
    setBusy(true)
    setError(null)
    setDeleted(null)
    try {
      await api.deleteUser(username, pin)
      setDeleted(username)
      onUsername('')
    } catch (e) {
      setError(errorText(e))
    } finally {
      setPin('')
      setBusy(false)
    }
  }

  return (
    <Page title="Account and data">
      <PrivacyNotice />
      <form onSubmit={submit} className="space-y-4 border-t border-slate-700 pt-6">
        <h2 className="text-xl font-semibold">Delete account</h2>
        <p className="text-slate-300">
          This removes the account, the face data and the attempt log. It cannot be undone.
        </p>
        <Field
          label="Username"
          value={username}
          onChange={(e) => onUsername(e.target.value)}
          autoComplete="off"
          maxLength={32}
          required
        />
        <PinField label="PIN" value={pin} onChange={setPin} />
        <ErrorText>{error}</ErrorText>
        {deleted && <p role="status">The account {deleted} and all its data were deleted.</p>}
        <Button type="submit" disabled={busy}>
          Delete account and data
        </Button>
      </form>
    </Page>
  )
}
