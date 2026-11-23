import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router'
import { api, type Evidence, type RunDetail } from '../api'
import { Card, ErrorNote, Stat, StatusBadge, engineLabel } from '../components/ui'

function Citation({ id, evidence, open, onToggle }: {
  id: string
  evidence: Evidence | undefined
  open: boolean
  onToggle: () => void
}) {
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-expanded={open}
      className={`ml-1 rounded px-1.5 py-0.5 font-mono text-xs ${
        open ? 'bg-indigo-600 text-white' : 'bg-indigo-50 text-indigo-700 hover:bg-indigo-100 dark:bg-indigo-950 dark:text-indigo-300'
      } ${evidence ? '' : 'line-through opacity-60'}`}
    >
      {id}
    </button>
  )
}

export function ReportPage() {
  const { runId } = useParams()
  const [run, setRun] = useState<RunDetail | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [openId, setOpenId] = useState<string | null>(null)

  useEffect(() => {
    if (runId) api.getRun(runId).then(setRun, (e: Error) => setError(e.message))
  }, [runId])

  if (error) return <ErrorNote message={error} />
  if (!run) return <p className="text-sm text-slate-500">Loading…</p>
  if (!run.report) {
    return (
      <Card>
        <div className="flex items-center gap-3">
          <StatusBadge status={run.status} />
          <span className="text-sm">This run has no report{run.error ? `: ${run.error}` : ' yet.'}</span>
        </div>
        <Link to={`/runs/${run.id}`} className="mt-3 inline-block text-sm text-indigo-600 hover:underline">
          Watch the run
        </Link>
      </Card>
    )
  }

  const report = run.report
  const byId = new Map(run.evidence.map((e) => [e.id, e]))
  const opened = openId ? byId.get(openId) : undefined
  const m = run.metrics

  return (
    <div className="grid gap-6 lg:grid-cols-3">
      <div className="space-y-5 lg:col-span-2">
        <Card>
          <p className="text-xs uppercase tracking-wide text-slate-500">{run.question}</p>
          <h1 className="mt-2 text-2xl font-semibold">{report.title}</h1>
          {report.summary && <p className="mt-3 text-slate-700 dark:text-slate-300">{report.summary}</p>}
        </Card>

        <Card title="Findings">
          {report.claims.length === 0 ? (
            <p className="text-sm text-slate-500">No claims were supported by the evidence.</p>
          ) : (
            <ul className="space-y-2 text-sm" aria-label="Findings">
              {report.claims.map((claim) => (
                <li key={claim.text} className="leading-relaxed">
                  {claim.text}
                  {claim.evidence_ids.map((id) => (
                    <Citation
                      key={id}
                      id={id}
                      evidence={byId.get(id)}
                      open={openId === id}
                      onToggle={() => setOpenId(openId === id ? null : id)}
                    />
                  ))}
                </li>
              ))}
            </ul>
          )}
        </Card>

        {report.recommendation && (
          <Card title="Recommendation">
            <p className="text-sm">{report.recommendation}</p>
          </Card>
        )}

        {report.removed_claims.length > 0 && (
          <Card title="Removed claims">
            <p className="mb-2 text-xs text-slate-500">
              The Validator could not match these to the evidence they cite, so they were dropped.
            </p>
            <ul className="space-y-1 text-sm text-slate-500 line-through" aria-label="Removed claims">
              {report.removed_claims.map((claim) => (
                <li key={claim.text}>{claim.text}</li>
              ))}
            </ul>
          </Card>
        )}
      </div>

      <aside className="space-y-5">
        <Card title="Source">
          {opened ? (
            <figure role="dialog" aria-label={`Evidence ${opened.id}`}>
              <figcaption className="text-sm font-medium">
                {opened.id} · {opened.source}
              </figcaption>
              <blockquote className="mt-2 border-l-2 border-indigo-300 pl-3 text-sm text-slate-600 dark:text-slate-300">
                {opened.snippet}
              </blockquote>
              <p className="mt-2 text-xs text-slate-500">Researcher's finding: {opened.claim}</p>
            </figure>
          ) : (
            <p className="text-sm text-slate-500">Click a citation to see the passage it points to.</p>
          )}
        </Card>
        <Card title="Run">
          <p className="mb-3 text-sm text-slate-500">
            {engineLabel(run.engine, run.mode)}
            {run.judge ? ` · judge ${run.judge}` : ' · no validation'}
          </p>
          <div className="grid grid-cols-2 gap-2">
            <Stat label="LLM calls" value={m.llm_calls ?? 0} />
            <Stat label="Memory hits" value={m.memory_hits ?? 0} />
            <Stat label="Tokens" value={((m.tokens_in ?? 0) + (m.tokens_out ?? 0)).toLocaleString()} />
            <Stat label="Corrections" value={m.corrections ?? 0} />
            <Stat label="Seconds" value={(m.seconds ?? 0).toFixed(0)} />
            <Stat label="Removed" value={m.claims_removed ?? 0} />
          </div>
          <Link to={`/runs/${run.id}`} className="mt-3 inline-block text-sm text-indigo-600 hover:underline">
            Replay the timeline
          </Link>
        </Card>
      </aside>
    </div>
  )
}
