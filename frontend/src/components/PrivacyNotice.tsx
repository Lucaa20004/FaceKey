/** What FaceKey stores and what it does not (docs/SPEC.md §1.3, §4.4). */
export function PrivacyNotice() {
  return (
    <div className="grid gap-6 sm:grid-cols-2">
      <section>
        <h2 className="mb-2 font-semibold">Stored on this computer</h2>
        <ul className="list-disc space-y-1 pl-5 text-slate-300">
          <li>Numbers that describe your face, encrypted</li>
          <li>Numbers that describe how you perform each action, encrypted</li>
          <li>Your username, chosen actions and a protected form of your PIN</li>
          <li>A log of attempts: time, result, scores and reaction times (not encrypted)</li>
        </ul>
      </section>
      <section>
        <h2 className="mb-2 font-semibold">Never stored</h2>
        <ul className="list-disc space-y-1 pl-5 text-slate-300">
          <li>Photos or video: every camera image is analyzed in memory and discarded</li>
          <li>Emotions: FaceKey checks movements you make on request, not feelings</li>
          <li>Anything on other computers: your face data does not leave this device</li>
        </ul>
      </section>
    </div>
  )
}
