import { useSyncExternalStore } from 'react'

/** Notify React when the part of the address after "#" changes. */
function subscribe(onChange: () => void): () => void {
  window.addEventListener('hashchange', onChange)
  return () => window.removeEventListener('hashchange', onChange)
}

/** The current page, taken from the address: `#/enroll` → `/enroll`. */
export function useRoute(): string {
  return useSyncExternalStore(subscribe, () => window.location.hash.slice(1) || '/')
}
