const AGENTS = [
  { name: 'Researcher', job: 'Gathers evidence from your documents and, optionally, the web.' },
  { name: 'Analyzer', job: 'Reasons over the evidence and drafts conclusions.' },
  { name: 'Validator', job: 'Checks every claim against the stored evidence.' },
  { name: 'Reporter', job: 'Writes the final report, with a citation for every claim.' },
]

export default function App() {
  return (
    <main className="mx-auto max-w-4xl px-4 py-12">
      <header className="mb-10">
        <h1 className="text-3xl font-semibold tracking-tight">AgentFlow AI</h1>
        <p className="mt-2 text-slate-600 dark:text-slate-400">
          Multi-agent research with a self-correcting validation loop.
        </p>
      </header>
      <section aria-label="Agents" className="grid gap-4 sm:grid-cols-2">
        {AGENTS.map((agent) => (
          <article
            key={agent.name}
            className="rounded-lg border border-slate-200 p-4 dark:border-slate-800"
          >
            <h2 className="font-medium">{agent.name}</h2>
            <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">{agent.job}</p>
          </article>
        ))}
      </section>
    </main>
  )
}
