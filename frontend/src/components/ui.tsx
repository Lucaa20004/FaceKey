import { useId, type ButtonHTMLAttributes, type InputHTMLAttributes, type ReactNode } from 'react'

/** Main or secondary button. */
export function Button({
  secondary = false,
  type = 'button',
  ...props
}: ButtonHTMLAttributes<HTMLButtonElement> & { secondary?: boolean }) {
  const colours = secondary
    ? 'bg-slate-800 text-slate-100 hover:bg-slate-700'
    : 'bg-sky-400 text-slate-950 hover:bg-sky-300'
  return (
    <button
      type={type}
      className={`rounded-lg px-5 py-2.5 font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-300 disabled:cursor-not-allowed disabled:opacity-40 ${colours}`}
      {...props}
    />
  )
}

/** Link that looks like a button. */
export function LinkButton({ href, children }: { href: string; children: ReactNode }) {
  return (
    <a
      href={href}
      className="inline-block rounded-lg bg-sky-400 px-5 py-2.5 font-medium text-slate-950 hover:bg-sky-300 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-sky-300"
    >
      {children}
    </a>
  )
}

/** Text input with its label and an optional hint. */
export function Field({
  label,
  hint,
  ...props
}: InputHTMLAttributes<HTMLInputElement> & { label: string; hint?: string }) {
  const id = useId()
  return (
    <div>
      <label htmlFor={id} className="mb-1 block text-sm font-medium text-slate-200">
        {label}
      </label>
      <input
        id={id}
        aria-describedby={hint ? `${id}-hint` : undefined}
        className="w-full rounded-lg border border-slate-600 bg-slate-950 px-3 py-2 text-slate-100 focus-visible:border-sky-400 focus-visible:outline-2 focus-visible:outline-sky-400 disabled:opacity-50"
        {...props}
      />
      {hint && (
        <p id={`${id}-hint`} className="mt-1 text-sm text-slate-400">
          {hint}
        </p>
      )}
    </div>
  )
}

/** PIN input: digits, hidden, never remembered by the browser. */
export function PinField(props: {
  label: string
  value: string
  hint?: string
  onChange: (pin: string) => void
}) {
  return (
    <Field
      label={props.label}
      hint={props.hint}
      value={props.value}
      onChange={(e) => props.onChange(e.target.value)}
      type="password"
      inputMode="numeric"
      autoComplete="off"
      maxLength={12}
      required
    />
  )
}

/** Error text, announced by screen readers. */
export function ErrorText({ children }: { children: ReactNode }) {
  if (!children) return null
  return (
    <p role="alert" className="rounded-lg border border-red-500/50 bg-red-950/60 px-4 py-3 text-red-100">
      {children}
    </p>
  )
}

/** Page column with a heading. */
export function Page({ title, children }: { title: string; children: ReactNode }) {
  return (
    <main className="mx-auto max-w-2xl space-y-6 px-6 py-10">
      <h1 className="text-3xl font-semibold tracking-tight text-balance">{title}</h1>
      {children}
    </main>
  )
}
