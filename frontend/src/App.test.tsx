import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'
import App from './App'

describe('App shell', () => {
  it('shows the product name', () => {
    render(<App />)
    expect(screen.getByRole('heading', { level: 1, name: 'AgentFlow AI' })).toBeInTheDocument()
  })

  it('lists the four agents', () => {
    render(<App />)
    for (const name of ['Researcher', 'Analyzer', 'Validator', 'Reporter']) {
      expect(screen.getByRole('heading', { level: 2, name })).toBeInTheDocument()
    }
  })
})
