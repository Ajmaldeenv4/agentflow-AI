import type { RunEvent } from '../api'

export interface Counters {
  tokens: number
  llmCalls: number
  memoryHits: number
  corrections: number
  flagged: number
}

export interface RunState {
  events: RunEvent[]
  activeAgent: string | null
  agentsSeen: string[]
  finished: boolean
  status: string | null
  counters: Counters
}

export const initialRunState: RunState = {
  events: [],
  activeAgent: null,
  agentsSeen: [],
  finished: false,
  status: null,
  counters: { tokens: 0, llmCalls: 0, memoryHits: 0, corrections: 0, flagged: 0 },
}

/** Fold one event into the run's state. Replays are safe: an event with a known seq is ignored. */
export function applyEvent(state: RunState, event: RunEvent): RunState {
  if (event.seq !== null && state.events.some((e) => e.seq === event.seq)) return state

  const counters = { ...state.counters }
  let { activeAgent, agentsSeen, finished, status } = state

  switch (event.type) {
    case 'agent_started':
      activeAgent = event.agent
      if (event.agent && !agentsSeen.includes(event.agent)) agentsSeen = [...agentsSeen, event.agent]
      break
    case 'llm_call':
      counters.llmCalls += 1
      counters.tokens += event.tokens
      break
    case 'memory_hit':
      counters.memoryHits += 1
      break
    case 'correction':
      counters.corrections += 1
      break
    case 'claim_flagged':
      counters.flagged += 1
      break
    case 'run_finished':
      finished = true
      activeAgent = null
      status = typeof event.payload.status === 'string' ? event.payload.status : 'succeeded'
      break
  }
  return { events: [...state.events, event], activeAgent, agentsSeen, finished, status, counters }
}

export function describeEvent(event: RunEvent): string {
  const p = event.payload
  switch (event.type) {
    case 'run_started':
      return `Run started (${p.engine ?? '?'} / ${p.mode ?? '?'})`
    case 'agent_started':
      return `${event.agent} is working`
    case 'tool_called':
      return `${p.tool}: “${p.query}” → ${(p.evidence_ids as string[] | undefined)?.join(', ') || 'no results'}`
    case 'llm_call':
      return `LLM call · ${p.tokens_in ?? 0} in / ${p.tokens_out ?? 0} out${p.purpose ? ` · ${p.purpose}` : ''}`
    case 'memory_hit':
      return 'Answered from memory (no LLM call)'
    case 'claim_flagged':
      return `Flagged (${p.verdict}): ${p.claim}`
    case 'correction':
      return `Sent back to the Analyzer (attempt ${p.attempt})`
    case 'agent_finished':
      return `${event.agent} finished`
    case 'run_finished':
      return `Run ${p.status ?? 'finished'}`
    case 'error':
      return `Error: ${p.message}`
  }
}
