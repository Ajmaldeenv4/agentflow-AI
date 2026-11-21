import type { ReactNode } from 'react'
import type { RunStatus } from '../api'

const STATUS_STYLES: Record<RunStatus, string> = {
  queued: 'bg-slate-100 text-slate-700 dark:bg-slate-800 dark:text-slate-300',
  running: 'bg-indigo-100 text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300',
  succeeded: 'bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300',
  failed: 'bg-rose-100 text-rose-700 dark:bg-rose-950 dark:text-rose-300',
}

export function StatusBadge({ status }: { status: RunStatus }) {
  return (
    <span className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${STATUS_STYLES[status]}`}>
      {status}
    </span>
  )
}

export function Stat({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
      <div className="text-xs text-slate-500 dark:text-slate-400">{label}</div>
      <div className="mt-1 text-xl font-semibold tabular-nums">{value}</div>
    </div>
  )
}

export function Card({ title, children }: { title?: string; children: ReactNode }) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900">
      {title && <h2 className="mb-3 text-sm font-semibold text-slate-600 dark:text-slate-300">{title}</h2>}
      {children}
    </section>
  )
}

export function ErrorNote({ message }: { message: string }) {
  return (
    <p role="alert" className="rounded-lg bg-rose-50 p-3 text-sm text-rose-700 dark:bg-rose-950 dark:text-rose-300">
      {message}
    </p>
  )
}

export const ENGINE_OPTIONS = [
  { value: 'crewai:sequential', label: 'CrewAI · sequential' },
  { value: 'crewai:hierarchical', label: 'CrewAI · hierarchical (manager)' },
  { value: 'autogen:sequential', label: 'AutoGen · group chat' },
] as const

export function engineLabel(engine: string, mode: string): string {
  return ENGINE_OPTIONS.find((o) => o.value === `${engine}:${mode}`)?.label ?? `${engine} / ${mode}`
}
