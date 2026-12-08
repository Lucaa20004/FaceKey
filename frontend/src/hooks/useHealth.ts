import { useEffect, useState } from 'react'

/** Body of the backend's `GET /health` response. */
export interface Health {
  status: string
  version: string
  models: Record<string, boolean>
}

export type HealthState =
  | { status: 'loading' }
  | { status: 'ok'; health: Health }
  | { status: 'down'; message: string }

const POLL_MS = 5000

/** Poll the backend's `/health` endpoint (proxied by Vite in dev). */
export function useHealth(): HealthState {
  const [state, setState] = useState<HealthState>({ status: 'loading' })

  useEffect(() => {
    const controller = new AbortController()

    /** Call /health once and store the result (or the error). */
    const check = async () => {
      try {
        const res = await fetch('/health', { signal: controller.signal })
        if (!res.ok) throw new Error(`HTTP ${res.status}`)
        setState({ status: 'ok', health: (await res.json()) as Health })
      } catch (err) {
        if (controller.signal.aborted) return
        setState({ status: 'down', message: err instanceof Error ? err.message : String(err) })
      }
    }

    void check()
    const id = window.setInterval(check, POLL_MS)
    return () => {
      controller.abort()
      window.clearInterval(id)
    }
  }, [])

  return state
}
