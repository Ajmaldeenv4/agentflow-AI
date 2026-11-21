import { useEffect, useReducer } from 'react'
import { type RunEvent, runSocketUrl } from '../api'
import { applyEvent, initialRunState, type RunState } from './runState'

type Action = { kind: 'event'; event: RunEvent } | { kind: 'reset' }

function reducer(state: RunState, action: Action): RunState {
  return action.kind === 'reset' ? initialRunState : applyEvent(state, action.event)
}

/** Live events for a run over the WebSocket. Reconnects once if the socket drops mid-run. */
export function useRunEvents(runId: string | undefined): RunState {
  const [state, dispatch] = useReducer(reducer, initialRunState)

  useEffect(() => {
    if (!runId) return
    dispatch({ kind: 'reset' })
    let socket: WebSocket | null = null
    let finished = false
    let retried = false
    let cancelled = false

    const connect = () => {
      socket = new WebSocket(runSocketUrl(runId))
      socket.onmessage = (message) => {
        const event = JSON.parse(message.data as string) as RunEvent
        if (event.type === 'run_finished') finished = true
        dispatch({ kind: 'event', event })
      }
      socket.onclose = () => {
        if (!cancelled && !finished && !retried) {
          retried = true
          window.setTimeout(connect, 1500) // replayed events are de-duplicated by seq
        }
      }
    }
    connect()
    return () => {
      cancelled = true
      socket?.close()
    }
  }, [runId])

  return state
}
