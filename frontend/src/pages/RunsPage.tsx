import { useEffect, useState } from 'react'
import { Link } from 'react-router'
import { api, isFinished, type RunSummary } from '../api'
import { Card, ErrorNote, StatusBadge, engineLabel } from '../components/ui'

export function RunsPage() {
  const [runs, setRuns] = useState<RunSummary[] | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    api.listRuns().then(setRuns, (e: Error) => setError(e.message))
  }, [])

  if (error) return <ErrorNote message={error} />
  if (!runs) return <p className="text-sm text-slate-500">Loading…</p>

  return (
    <Card title="Runs">
      {runs.length === 0 ? (
        <p className="text-sm text-slate-500">
          No runs yet. <Link to="/" className="text-indigo-600 hover:underline">Start one</Link>.
        </p>
      ) : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-xs uppercase text-slate-500">
              <tr>
                <th className="py-2 pr-4">Question</th>
                <th className="py-2 pr-4">Engine</th>
                <th className="py-2 pr-4">Status</th>
                <th className="py-2 pr-4 text-right">LLM calls</th>
                <th className="py-2 pr-4 text-right">Tokens</th>
                <th className="py-2 pr-4 text-right">Memory hits</th>
                <th className="py-2 pr-4 text-right">Corrections</th>
                <th className="py-2 pr-4 text-right">Seconds</th>
                <th className="py-2">Started</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
              {runs.map((run) => {
                const m = run.metrics
                const target = isFinished(run.status) ? `/runs/${run.id}/report` : `/runs/${run.id}`
                return (
                  <tr key={run.id}>
                    <td className="max-w-xs truncate py-2 pr-4">
                      <Link to={target} className="font-medium text-indigo-600 hover:underline">
                        {run.question}
                      </Link>
                    </td>
                    <td className="py-2 pr-4 whitespace-nowrap text-slate-600 dark:text-slate-300">
                      {engineLabel(run.engine, run.mode)}
                      {!run.validation && ' · no validation'}
                    </td>
                    <td className="py-2 pr-4">
                      <StatusBadge status={run.status} />
                    </td>
                    <td className="py-2 pr-4 text-right tabular-nums">{m.llm_calls ?? '–'}</td>
                    <td className="py-2 pr-4 text-right tabular-nums">
                      {m.tokens_in !== undefined ? ((m.tokens_in ?? 0) + (m.tokens_out ?? 0)).toLocaleString() : '–'}
                    </td>
                    <td className="py-2 pr-4 text-right tabular-nums">{m.memory_hits ?? '–'}</td>
                    <td className="py-2 pr-4 text-right tabular-nums">{m.corrections ?? '–'}</td>
                    <td className="py-2 pr-4 text-right tabular-nums">
                      {m.seconds !== undefined ? m.seconds.toFixed(0) : '–'}
                    </td>
                    <td className="py-2 whitespace-nowrap text-slate-500">
                      {new Date(run.created_at).toLocaleString()}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  )
}
