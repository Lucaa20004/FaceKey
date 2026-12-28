import { useEffect, useState } from 'react'

/**
 * Time left, as a bar and in seconds. For display only: the server decides what is late.
 *
 * Starts when it is mounted; give it a new `key` to restart it.
 */
export function Countdown({ seconds, label }: { seconds: number; label: string }) {
  const [left, setLeft] = useState(seconds)

  useEffect(() => {
    const end = performance.now() + seconds * 1000
    const timer = window.setInterval(
      () => setLeft(Math.max(0, (end - performance.now()) / 1000)),
      100,
    )
    return () => window.clearInterval(timer)
  }, [seconds])

  return (
    <div role="timer" aria-label={label}>
      <div className="mb-1 flex justify-between text-sm text-slate-300">
        <span>{label}</span>
        <span className="tabular-nums">{Math.ceil(left)} s</span>
      </div>
      <div className="h-1.5 overflow-hidden rounded-full bg-slate-700">
        <div
          className={`h-full ${left < seconds / 4 ? 'bg-amber-400' : 'bg-sky-400'}`}
          style={{ width: `${(left / seconds) * 100}%` }}
        />
      </div>
    </div>
  )
}
