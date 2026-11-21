import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'
import type { RunDetail, RunEvent, RunSummary } from './api'
import App from './App'
import { applyEvent, initialRunState } from './lib/runState'
import { NewRun } from './pages/NewRun'
import { ReportPage } from './pages/ReportPage'
import { RunsPage } from './pages/RunsPage'

function mockFetch(handler: (url: string, init?: RequestInit) => unknown) {
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    const body = handler(url, init)
    return new Response(JSON.stringify(body), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    })
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

afterEach(() => {
  vi.unstubAllGlobals()
})

const summary: RunSummary = {
  id: 'run-1',
  question: 'Which battery for a budget e-scooter?',
  engine: 'crewai',
  mode: 'sequential',
  validation: true,
  judge: 'gemini:gemini-3.8-flash',
  status: 'succeeded',
  created_at: '2026-01-01T00:00:00Z',
  started_at: null,
  finished_at: null,
  metrics: { llm_calls: 6, tokens_in: 5000, tokens_out: 1200, memory_hits: 2, corrections: 1, seconds: 240 },
}

const detail: RunDetail = {
  ...summary,
  report: {
    title: 'LFP for budget scooters',
    summary: 'LFP is cheap and safe.',
    claims: [{ text: 'LFP cells are inexpensive.', evidence_ids: ['E1'] }],
    recommendation: 'Choose LFP.',
    removed_claims: [{ text: 'Sodium-ion is the cheapest.', evidence_ids: ['E2'] }],
  },
  report_markdown: '# LFP',
  evidence: [
    {
      id: 'E1',
      run_id: 'run-1',
      claim: 'LFP is cheap',
      source: 'batteries.pdf p.1',
      snippet: 'LFP cells are inexpensive and thermally stable.',
      agent: 'researcher',
      created_at: '2026-01-01T00:00:00Z',
    },
  ],
  agent_outputs: {},
  error: null,
}

function event(type: RunEvent['type'], seq: number, extra: Partial<RunEvent> = {}): RunEvent {
  return {
    run_id: 'run-1',
    type,
    ts: '2026-01-01T00:00:00Z',
    agent: null,
    payload: {},
    tokens: 0,
    latency_ms: 0,
    seq,
    ...extra,
  }
}

describe('App shell', () => {
  it('shows the product name and navigation', () => {
    mockFetch(() => [])
    render(
      <MemoryRouter>
        <App />
      </MemoryRouter>,
    )
    expect(screen.getByRole('heading', { level: 1, name: 'AgentFlow AI' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: 'Runs' })).toHaveAttribute('href', '/runs')
  })
})

describe('run state', () => {
  it('counts tokens, calls, hits and corrections, and ignores replayed events', () => {
    const events = [
      event('agent_started', 1, { agent: 'researcher' }),
      event('llm_call', 2, { agent: 'researcher', tokens: 100 }),
      event('memory_hit', 3, { agent: 'analyzer' }),
      event('claim_flagged', 4),
      event('correction', 5),
      event('llm_call', 2, { tokens: 100 }), // replayed duplicate
      event('run_finished', 6, { payload: { status: 'succeeded' } }),
    ]
    const state = events.reduce(applyEvent, initialRunState)

    expect(state.counters).toEqual({ tokens: 100, llmCalls: 1, memoryHits: 1, corrections: 1, flagged: 1 })
    expect(state.agentsSeen).toEqual(['researcher'])
    expect(state.finished).toBe(true)
    expect(state.status).toBe('succeeded')
    expect(state.activeAgent).toBeNull()
    expect(state.events).toHaveLength(6)
  })
})

describe('report page', () => {
  it('shows claims with clickable citations and the removed claims', async () => {
    mockFetch(() => detail)
    render(
      <MemoryRouter initialEntries={['/runs/run-1/report']}>
        <Routes>
          <Route path="/runs/:runId/report" element={<ReportPage />} />
        </Routes>
      </MemoryRouter>,
    )

    expect(await screen.findByRole('heading', { name: 'LFP for budget scooters' })).toBeInTheDocument()
    expect(screen.getByText('LFP cells are inexpensive.')).toBeInTheDocument()
    expect(screen.getByText('Sodium-ion is the cheapest.')).toBeInTheDocument()

    await userEvent.click(screen.getByRole('button', { name: 'E1' }))

    const source = screen.getByRole('dialog', { name: 'Evidence E1' })
    expect(source).toHaveTextContent('batteries.pdf p.1')
    expect(source).toHaveTextContent('LFP cells are inexpensive and thermally stable.')
  })
})

describe('runs page', () => {
  it('lists runs with their metrics', async () => {
    mockFetch(() => [summary])
    render(
      <MemoryRouter>
        <RunsPage />
      </MemoryRouter>,
    )

    const link = await screen.findByRole('link', { name: summary.question })
    expect(link).toHaveAttribute('href', '/runs/run-1/report')
    const row = link.closest('tr')!
    expect(row).toHaveTextContent('CrewAI · sequential')
    expect(row).toHaveTextContent('6,200')
    expect(row).toHaveTextContent('240')
  })
})

describe('new run page', () => {
  it('starts a run with the chosen engine and opens it', async () => {
    const fetchMock = mockFetch((url) => (url === '/api/runs' ? { run_id: 'run-9' } : {}))
    render(
      <MemoryRouter initialEntries={['/']}>
        <Routes>
          <Route path="/" element={<NewRun />} />
          <Route path="/runs/:runId" element={<p>live view</p>} />
        </Routes>
      </MemoryRouter>,
    )

    await userEvent.type(screen.getByLabelText('Question'), 'Which battery is best?')
    await userEvent.selectOptions(screen.getByLabelText('Engine'), 'autogen:sequential')
    await userEvent.click(screen.getByRole('checkbox', { name: 'Validation loop' }))
    await userEvent.click(screen.getByRole('button', { name: 'Start run' }))

    await waitFor(() => expect(screen.getByText('live view')).toBeInTheDocument())
    const [, init] = fetchMock.mock.calls[0]
    expect(JSON.parse(init!.body as string)).toEqual({
      question: 'Which battery is best?',
      engine: 'autogen',
      mode: 'sequential',
      validation: false,
      use_cache: true,
    })
  })
})
