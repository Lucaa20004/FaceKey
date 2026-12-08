import { useCamera } from './hooks/useCamera'
import { useHealth, type HealthState } from './hooks/useHealth'

/** Coloured pill showing whether the backend is reachable and its models are present. */
function HealthBadge({ state }: { state: HealthState }) {
  if (state.status === 'loading') {
    return <span className="rounded-full bg-slate-700 px-3 py-1 text-sm">Backend: checking…</span>
  }
  if (state.status === 'down') {
    return (
      <span className="rounded-full bg-red-600/80 px-3 py-1 text-sm" title={state.message}>
        Backend: unreachable
      </span>
    )
  }
  const { version, models } = state.health
  const missing = Object.entries(models)
    .filter(([, present]) => !present)
    .map(([name]) => name)
  return (
    <span
      className={`rounded-full px-3 py-1 text-sm ${missing.length ? 'bg-amber-600/80' : 'bg-emerald-600/80'}`}
      title={missing.length ? `Missing models: ${missing.join(', ')}` : 'All models present'}
    >
      Backend: ok · v{version}
      {missing.length > 0 && ` · missing ${missing.join(', ')}`}
    </span>
  )
}

/** Main page: header with backend status and the live webcam preview. */
export default function App() {
  const health = useHealth()
  const { videoRef, state: camera } = useCamera()

  return (
    <div className="min-h-screen bg-slate-900 text-slate-100">
      <header className="flex items-center justify-between border-b border-slate-800 px-6 py-4">
        <h1 className="text-2xl font-semibold tracking-tight">FaceKey</h1>
        <HealthBadge state={health} />
      </header>

      <main className="mx-auto flex max-w-3xl flex-col items-center gap-4 p-6">
        <div className="relative aspect-[4/3] w-full overflow-hidden rounded-xl bg-black">
          {/* Mirrored for display only; the backend will receive unmirrored frames. */}
          <video
            ref={videoRef}
            className="h-full w-full -scale-x-100 object-cover"
            playsInline
            muted
          />
          {camera.status !== 'live' && (
            <div className="absolute inset-0 flex items-center justify-center p-6 text-center">
              {camera.status === 'starting' ? 'Starting camera…' : `Camera error — ${camera.message}`}
            </div>
          )}
        </div>
        {camera.status === 'live' && (
          <p className="text-sm text-slate-400">
            Camera {camera.width}×{camera.height}. Frames stay in memory and are never stored.
          </p>
        )}
      </main>
    </div>
  )
}
