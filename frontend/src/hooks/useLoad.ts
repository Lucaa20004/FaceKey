import { useEffect, useState } from 'react'
import { errorText } from '../lib/api'

export interface Loaded<T> {
  data: T | null
  error: string | null
}

/** Load something once when the component appears. `load` must be a stable function. */
export function useLoad<T>(load: () => Promise<T>): Loaded<T> {
  const [state, setState] = useState<Loaded<T>>({ data: null, error: null })

  useEffect(() => {
    let cancelled = false
    load().then(
      (data) => !cancelled && setState({ data, error: null }),
      (error: unknown) => !cancelled && setState({ data: null, error: errorText(error) }),
    )
    return () => {
      cancelled = true
    }
  }, [load])

  return state
}
