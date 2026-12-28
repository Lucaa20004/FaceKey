import { useState } from 'react'
import { HealthBadge } from './components/HealthBadge'
import { useRoute } from './hooks/useRoute'
import { AccountPage } from './pages/AccountPage'
import { BankPage } from './pages/BankPage'
import { EnrollPage } from './pages/EnrollPage'
import { HomePage } from './pages/HomePage'

const LINKS = [
  { path: '/enroll', label: 'Set up' },
  { path: '/bank', label: 'Demo bank' },
  { path: '/account', label: 'Account' },
]

/** Header with navigation, and the page for the current address. */
export default function App() {
  const route = useRoute()
  const [username, setUsername] = useState('') // shared, so it is typed only once
  const user = { username, onUsername: setUsername }

  return (
    <div className="min-h-screen bg-slate-900 text-slate-100">
      <header className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2 border-b border-slate-800 px-6 py-4">
        <a href="#/" className="text-xl font-semibold tracking-tight">
          FaceKey
        </a>
        <nav className="flex gap-5">
          {LINKS.map((link) => (
            <a
              key={link.path}
              href={`#${link.path}`}
              aria-current={route === link.path ? 'page' : undefined}
              className="text-slate-300 hover:text-white aria-[current=page]:text-sky-300"
            >
              {link.label}
            </a>
          ))}
        </nav>
      </header>
      <HealthBadge />
      {route === '/enroll' && <EnrollPage {...user} />}
      {route === '/bank' && <BankPage {...user} />}
      {route === '/account' && <AccountPage {...user} />}
      {!LINKS.some((link) => link.path === route) && <HomePage />}
    </div>
  )
}
