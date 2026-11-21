import { type FormEvent, useState } from 'react'
import { useNavigate } from 'react-router'
import { api, type Engine, type Mode, type UploadedDocument } from '../api'
import { Card, ENGINE_OPTIONS, ErrorNote } from '../components/ui'

export function NewRun() {
  const navigate = useNavigate()
  const [question, setQuestion] = useState('')
  const [combo, setCombo] = useState<string>(ENGINE_OPTIONS[0].value)
  const [validation, setValidation] = useState(true)
  const [useCache, setUseCache] = useState(true)
  const [file, setFile] = useState<File | null>(null)
  const [uploaded, setUploaded] = useState<UploadedDocument[]>([])
  const [busy, setBusy] = useState<'upload' | 'run' | null>(null)
  const [error, setError] = useState<string | null>(null)

  async function upload() {
    if (!file) return
    setBusy('upload')
    setError(null)
    try {
      const document = await api.uploadDocument(file)
      setUploaded((docs) => [...docs, document])
      setFile(null)
    } catch (e) {
      setError(`Upload failed: ${(e as Error).message}`)
    } finally {
      setBusy(null)
    }
  }

  async function start(event: FormEvent) {
    event.preventDefault()
    const [engine, mode] = combo.split(':') as [Engine, Mode]
    setBusy('run')
    setError(null)
    try {
      const { run_id } = await api.startRun({
        question: question.trim(),
        engine,
        mode,
        validation,
        use_cache: useCache,
      })
      navigate(`/runs/${run_id}`)
    } catch (e) {
      setError(`Could not start the run: ${(e as Error).message}`)
      setBusy(null)
    }
  }

  return (
    <div className="grid gap-6 lg:grid-cols-3">
      <form onSubmit={start} className="lg:col-span-2">
        <Card title="Ask a question">
          <label htmlFor="question" className="sr-only">
            Question
          </label>
          <textarea
            id="question"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            rows={4}
            placeholder="Compare the battery chemistries in the documents and recommend one for a budget e-scooter."
            className="w-full rounded-lg border border-slate-300 bg-white p-3 text-sm outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-100 dark:border-slate-700 dark:bg-slate-950"
          />
          <div className="mt-4 flex flex-wrap items-center gap-4 text-sm">
            <label className="flex items-center gap-2">
              Engine
              <select
                aria-label="Engine"
                value={combo}
                onChange={(e) => setCombo(e.target.value)}
                className="rounded-lg border border-slate-300 bg-white px-2 py-1.5 dark:border-slate-700 dark:bg-slate-950"
              >
                {ENGINE_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={validation} onChange={(e) => setValidation(e.target.checked)} />
              Validation loop
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={useCache} onChange={(e) => setUseCache(e.target.checked)} />
              Reuse memory
            </label>
            <button
              type="submit"
              disabled={question.trim().length < 3 || busy !== null}
              className="ml-auto rounded-lg bg-indigo-600 px-4 py-2 font-medium text-white hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {busy === 'run' ? 'Starting…' : 'Start run'}
            </button>
          </div>
        </Card>
      </form>

      <Card title="Documents">
        <p className="mb-3 text-sm text-slate-500 dark:text-slate-400">
          Upload PDF, Markdown or text files. The agents can only cite what is uploaded.
        </p>
        <label htmlFor="document" className="sr-only">
          Document
        </label>
        <input
          id="document"
          type="file"
          accept=".pdf,.md,.markdown,.txt"
          onChange={(e) => setFile(e.target.files?.[0] ?? null)}
          className="block w-full text-sm file:mr-3 file:rounded-lg file:border-0 file:bg-slate-100 file:px-3 file:py-1.5 dark:file:bg-slate-800"
        />
        <button
          type="button"
          onClick={upload}
          disabled={!file || busy !== null}
          className="mt-3 rounded-lg border border-slate-300 px-3 py-1.5 text-sm font-medium hover:bg-slate-50 disabled:opacity-50 dark:border-slate-700 dark:hover:bg-slate-800"
        >
          {busy === 'upload' ? 'Uploading…' : 'Upload'}
        </button>
        {uploaded.length > 0 && (
          <ul className="mt-4 space-y-1 text-sm">
            {uploaded.map((d) => (
              <li key={d.doc_id}>
                <span className="font-medium">{d.filename}</span>{' '}
                <span className="text-slate-500">· {d.chunks} chunks</span>
              </li>
            ))}
          </ul>
        )}
      </Card>

      {error && (
        <div className="lg:col-span-3">
          <ErrorNote message={error} />
        </div>
      )}
    </div>
  )
}
