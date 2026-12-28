import type { Scores } from '../lib/stream'

/** Dev only: live action scores and verifier state. The server sends them in debug mode. */
export function DebugOverlay({ state, scores }: { state: string; scores: Scores | null }) {
  return (
    <section
      aria-label="Debug"
      className="rounded-lg border border-amber-500/40 bg-slate-950 p-4 font-mono text-xs"
    >
      <p className="mb-2 text-amber-300">debug · {state}</p>
      {scores === null ? (
        <p className="text-slate-400">no face data</p>
      ) : (
        <dl className="grid grid-cols-[auto_1fr_auto] items-center gap-x-3 gap-y-1">
          {Object.entries(scores).map(([action, score]) => (
            <div key={action} className="contents">
              <dt>{action}</dt>
              <dd className="h-2 bg-slate-800">
                <div className="h-full bg-amber-400" style={{ width: `${score * 100}%` }} />
              </dd>
              <dd className="tabular-nums">{score.toFixed(2)}</dd>
            </div>
          ))}
        </dl>
      )}
    </section>
  )
}

/** Dev only: the scores behind a decision. */
export function DebugResult({ debug }: { debug: Record<string, unknown> | undefined }) {
  if (!debug) return null
  return (
    <pre className="overflow-x-auto rounded-lg border border-amber-500/40 bg-slate-950 p-4 text-left text-xs text-amber-200">
      {JSON.stringify(debug, null, 2)}
    </pre>
  )
}
