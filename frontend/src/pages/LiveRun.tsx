import { useEffect, useRef, useState } from 'react'
import { Link, useParams } from 'react-router'
import { api, type RunDetail } from '../api'
import { AgentGraph } from '../components/AgentGraph'
import { Card, ErrorNote, Stat, StatusBadge, engineLabel } from '../components/ui'
import { describeEvent } from '../lib/runState'
import { useRunEvents } from '../lib/useRunEvents'

export function LiveRun() {
  const { runId } = useParams()
  const state = useRunEvents(runId)
  const [run, setRun] = useState<RunDetail | null>(null)
  const [error, setError] = useState<string | null>(null)
  const timelineEnd = useRef<HTMLLIElement>(null)

  // Load the run once, and again when it finishes (for the final status and metrics).
  useEffect(() => {
    if (!runId) return
    api.getRun(runId).then(setRun, (e: Error) => setError(e.message))
  }, [runId, state.finished])

  useEffect(() => {
    timelineEnd.current?.scrollIntoView?.({ block: 'nearest' })
  }, [state.events.length])

  if (error) return <ErrorNote message={error} />
  const status = (state.finished ? state.status : null) ?? run?.status ?? 'queued'

  return (
    <div className="space-y-5">
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold">{run?.question ?? 'Loading…'}</h1>
          {run && (
            <p className="mt-1 text-sm text-slate-500">
              {engineLabel(run.engine, run.mode)} · validation {run.validation ? 'on' : 'off'}
              {run.judge ? ` · judge ${run.judge}` : ''}
            </p>
          )}
        </div>
        <div className="flex items-center gap-3">
          <StatusBadge status={status as RunDetail['status']} />
          {state.finished && (
            <Link
              to={`/runs/${runId}/report`}
              className="rounded-lg bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white hover:bg-indigo-500"
            >
              View report
            </Link>
          )}
        </div>
      </header>

      <AgentGraph
        activeAgent={state.activeAgent}
        agentsSeen={state.agentsSeen}
        hierarchical={run?.mode === 'hierarchical'}
      />

      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        <Stat label="Tokens" value={state.counters.tokens.toLocaleString()} />
        <Stat label="LLM calls" value={state.counters.llmCalls} />
        <Stat label="Memory hits" value={state.counters.memoryHits} />
        <Stat label="Claims flagged" value={state.counters.flagged} />
        <Stat label="Corrections" value={state.counters.corrections} />
      </div>

      <Card title="Timeline">
        {state.events.length === 0 ? (
          <p className="text-sm text-slate-500">Waiting for the first event…</p>
        ) : (
          <ol className="max-h-96 space-y-1 overflow-y-auto font-mono text-xs" aria-label="Event timeline">
            {state.events.map((event, index) => (
              <li key={event.seq ?? index} className="flex gap-3">
                <time className="shrink-0 text-slate-400">{new Date(event.ts).toLocaleTimeString()}</time>
                <span className="w-24 shrink-0 text-indigo-600 dark:text-indigo-400">{event.agent ?? 'run'}</span>
                <span className={event.type === 'claim_flagged' || event.type === 'error' ? 'text-rose-600' : ''}>
                  {describeEvent(event)}
                  {event.latency_ms > 0 && event.type === 'llm_call' && (
                    <span className="text-slate-400"> · {(event.latency_ms / 1000).toFixed(1)} s</span>
                  )}
                </span>
              </li>
            ))}
            <li ref={timelineEnd} aria-hidden />
          </ol>
        )}
      </Card>
    </div>
  )
}
