import { useHealth } from '../hooks/useHealth'

/** Shows only problems: backend unreachable or model files missing. */
export function HealthBadge() {
  const state = useHealth()
  if (state.status === 'loading') return null
  if (state.status === 'down') {
    return (
      <p role="status" className="bg-red-900 px-6 py-2 text-sm text-red-50">
        The FaceKey backend is not reachable. Start it with “make backend”.
      </p>
    )
  }
  const missing = Object.entries(state.health.models)
    .filter(([, present]) => !present)
    .map(([name]) => name)
  if (missing.length === 0) return null
  return (
    <p role="status" className="bg-amber-900 px-6 py-2 text-sm text-amber-50">
      Model files are missing ({missing.join(', ')}). Download them with “make models”.
    </p>
  )
}
