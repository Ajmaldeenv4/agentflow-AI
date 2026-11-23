export type Engine = 'crewai' | 'autogen'
export type Mode = 'sequential' | 'hierarchical'
export type RunStatus = 'queued' | 'running' | 'succeeded' | 'failed'

export type EventType =
  | 'run_started'
  | 'agent_started'
  | 'tool_called'
  | 'memory_hit'
  | 'llm_call'
  | 'claim_flagged'
  | 'correction'
  | 'agent_finished'
  | 'run_finished'
  | 'error'

export interface Claim {
  text: string
  evidence_ids: string[]
}

export interface Report {
  title: string
  summary: string
  claims: Claim[]
  recommendation: string
  removed_claims: Claim[]
}

export interface Evidence {
  id: string
  run_id: string
  claim: string
  source: string
  snippet: string
  agent: string
  created_at: string
}

export interface RunSummary {
  id: string
  question: string
  engine: Engine
  mode: Mode
  validation: boolean
  judge: string | null
  status: RunStatus
  created_at: string
  started_at: string | null
  finished_at: string | null
  metrics: Record<string, number>
}

export interface RunDetail extends RunSummary {
  report: Report | null
  report_markdown: string | null
  evidence: Evidence[]
  agent_outputs: Record<string, string>
  error: string | null
}

export interface RunEvent {
  run_id: string
  type: EventType
  ts: string
  agent: string | null
  payload: Record<string, unknown>
  tokens: number
  latency_ms: number
  seq: number | null
}

export interface StartRun {
  question: string
  engine: Engine
  mode: Mode
  validation: boolean
  use_cache: boolean
}

export interface UploadedDocument {
  doc_id: string
  filename: string
  chunks: number
}

// The API lives under /api on the dashboard's own origin: Vite (dev) and nginx (Docker) strip the
// prefix and forward to FastAPI. A separate prefix keeps API paths apart from page routes like /runs.
const BASE: string = import.meta.env.VITE_API_URL ?? '/api'

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, init)
  if (!response.ok) {
    let detail: unknown = response.statusText
    try {
      detail = (await response.json()).detail ?? detail
    } catch {
      // not JSON; keep the status text
    }
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail))
  }
  return (await response.json()) as T
}

export const api = {
  startRun: (body: StartRun) =>
    request<{ run_id: string }>('/runs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),
  getRun: (id: string) => request<RunDetail>(`/runs/${id}`),
  listRuns: (limit = 50) => request<RunSummary[]>(`/runs?limit=${limit}`),
  getEvents: (id: string) => request<RunEvent[]>(`/runs/${id}/events`),
  uploadDocument: (file: File) => {
    const form = new FormData()
    form.append('file', file)
    return request<UploadedDocument>('/documents', { method: 'POST', body: form })
  },
}

export function runSocketUrl(id: string): string {
  const base = BASE.startsWith('http') ? BASE : `${window.location.origin}${BASE}`
  return `${base.replace(/^http/, 'ws')}/ws/runs/${id}`
}

export const isFinished = (status: RunStatus) => status === 'succeeded' || status === 'failed'
