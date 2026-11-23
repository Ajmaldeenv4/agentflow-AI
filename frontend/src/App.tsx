import { NavLink, Route, Routes } from 'react-router'
import { LiveRun } from './pages/LiveRun'
import { NewRun } from './pages/NewRun'
import { ReportPage } from './pages/ReportPage'
import { RunsPage } from './pages/RunsPage'

function navClass({ isActive }: { isActive: boolean }) {
  return `rounded-lg px-3 py-1.5 text-sm font-medium ${
    isActive ? 'bg-slate-900 text-white dark:bg-white dark:text-slate-900' : 'text-slate-600 hover:bg-slate-100 dark:text-slate-300 dark:hover:bg-slate-800'
  }`
}

export default function App() {
  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950">
      <header className="border-b border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
        <div className="mx-auto flex max-w-6xl items-center gap-6 px-4 py-3">
          <div>
            <h1 className="text-lg font-semibold tracking-tight">AgentFlow AI</h1>
            <p className="text-xs text-slate-500">Researcher · Analyzer · Validator · Reporter</p>
          </div>
          <nav className="ml-auto flex gap-1" aria-label="Main">
            <NavLink to="/" end className={navClass}>
              New run
            </NavLink>
            <NavLink to="/runs" end className={navClass}>
              Runs
            </NavLink>
          </nav>
        </div>
      </header>
      <main className="mx-auto max-w-6xl px-4 py-8">
        <Routes>
          <Route path="/" element={<NewRun />} />
          <Route path="/runs" element={<RunsPage />} />
          <Route path="/runs/:runId" element={<LiveRun />} />
          <Route path="/runs/:runId/report" element={<ReportPage />} />
        </Routes>
      </main>
    </div>
  )
}
