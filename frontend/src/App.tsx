import { BrowserRouter as Router, Routes, Route, Link, NavLink } from 'react-router-dom'
import Dashboard from './pages/Dashboard'
import Predictions from './pages/Predictions'
import Rankings from './pages/Rankings'
import Explanations from './pages/Explanations'

const NAV = [
  { to: '/', label: 'Clubhouse', end: true },
  { to: '/predictions', label: 'Predictions' },
  { to: '/rankings', label: 'Leaderboard' },
  { to: '/explanations', label: 'Explanations' },
]

export function FlagMark({ className = '' }: { className?: string }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden>
      <circle cx="16" cy="16" r="15" fill="#2c6e45" />
      <path d="M12 7v18" stroke="#f6f1e3" strokeWidth="1.8" strokeLinecap="round" />
      <path d="M13 7.5l10 3.6-10 3.6z" fill="#e4c766" />
      <ellipse cx="12" cy="25" rx="5" ry="1.5" fill="#0a2219" opacity=".6" />
    </svg>
  )
}

export default function App() {
  return (
    <Router>
      <div className="min-h-screen flex flex-col">
        <nav className="sticky top-0 z-50 h-16 bg-pine/95 backdrop-blur border-b border-cream/10 text-cream">
          <div className="max-w-6xl h-full mx-auto px-4 sm:px-6 flex items-center justify-between gap-4">
            <Link to="/" className="flex items-center gap-2.5 shrink-0">
              <FlagMark className="w-8 h-8" />
              <span className="font-display text-xl font-semibold tracking-tight hidden sm:inline">
                PGA Analysis
              </span>
            </Link>
            <div className="flex gap-1 overflow-x-auto text-sm">
              {NAV.map(({ to, label, end }) => (
                <NavLink
                  key={to}
                  to={to}
                  end={end}
                  className={({ isActive }) =>
                    `relative px-3 py-2 rounded-full whitespace-nowrap transition ${
                      isActive ? 'text-gold-light' : 'text-cream/75 hover:text-cream hover:bg-cream/5'
                    }`
                  }
                >
                  {({ isActive }) => (
                    <>
                      {label}
                      {isActive && (
                        <span className="absolute left-1/2 -translate-x-1/2 bottom-0.5 w-1 h-1 rounded-full bg-gold-light" />
                      )}
                    </>
                  )}
                </NavLink>
              ))}
            </div>
          </div>
        </nav>

        <main className="flex-1">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/predictions" element={<Predictions />} />
            <Route path="/rankings" element={<Rankings />} />
            <Route path="/explanations" element={<Explanations />} />
          </Routes>
        </main>

        <footer className="bg-pine-deep text-cream/60">
          <div className="max-w-6xl mx-auto px-4 sm:px-6 py-8 flex flex-col sm:flex-row items-center justify-between gap-3 text-sm">
            <div className="flex items-center gap-2">
              <FlagMark className="w-5 h-5" />
              <span className="font-display text-cream/80">PGA Analysis</span>
            </div>
            <p>API v1.0 · ML-powered course fit &amp; outcome predictions</p>
          </div>
        </footer>
      </div>
    </Router>
  )
}
