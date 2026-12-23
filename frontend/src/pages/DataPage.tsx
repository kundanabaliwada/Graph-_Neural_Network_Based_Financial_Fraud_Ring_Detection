import { useEffect, useState } from "react"
import { api, ApiError, type Dataset } from "../lib/api"
import { formatLocal } from "../lib/format"
import { Banner, Button, Card, Input, PageHeader, Select } from "../components/ui"

export function DataPage() {
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [selected, setSelected] = useState<Dataset | null>(null)
  const [preview, setPreview] = useState<Record<string, unknown>[]>([])
  const [columns, setColumns] = useState<string[]>([])
  const [summary, setSummary] = useState("")
  const [error, setError] = useState("")
  const [errors, setErrors] = useState<string[]>([])
  const [seed, setSeed] = useState(42)
  const [preset, setPreset] = useState("standard")
  const [busy, setBusy] = useState(false)

  async function refresh(preferId?: string) {
    const rows = await api.datasets()
    setDatasets(rows)
    const next = rows.find((row) => row.id === preferId) ?? rows.find((row) => row.source === "demo") ?? rows[0] ?? null
    setSelected(next)
    if (next) {
      const data = await api.preview(next.id)
      setPreview(data.rows)
      setColumns(data.columns.filter((col) => col !== "scenario" && col !== "is_fraud"))
      setSummary(data.summary)
    } else {
      setPreview([])
      setSummary("")
    }
  }

  useEffect(() => {
    refresh().catch((err: Error) => setError(err.message))
  }, [])

  async function loadDemo() {
    setBusy(true)
    setError("")
    setErrors([])
    try {
      const created = await api.loadDemo(seed, preset)
      await refresh(created.id)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not load demo data")
    } finally {
      setBusy(false)
    }
  }

  async function onUpload(file: File | undefined) {
    if (!file) return
    setBusy(true)
    setError("")
    setErrors([])
    try {
      const created = await api.upload(file)
      await refresh(created.id)
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message)
        setErrors(err.errors)
      } else {
        setError("Upload failed")
      }
    } finally {
      setBusy(false)
    }
  }

  return (
    <div>
      <PageHeader title="Data management" subtitle="Load the documented demo scenario or upload a transaction CSV. Labels are optional and missing labels are never treated as negatives." />
      {error && <Banner tone="error">{error}</Banner>}
      {errors.map((item) => <Banner key={item} tone="error">{item}</Banner>)}
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <h2 className="mb-3 text-sm font-medium">Demo dataset</h2>
          <label className="mb-2 block text-sm text-[var(--muted)]">Seed</label>
          <Input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
          <label className="mb-2 mt-3 block text-sm text-[var(--muted)]">Preset</label>
          <Select value={preset} onChange={(e) => setPreset(e.target.value)}>
            <option value="standard">Standard, with look-alike payments</option>
            <option value="easy">Easy, original planted rings</option>
          </Select>
          <Button className="mt-3" disabled={busy} onClick={() => void loadDemo()}>Generate and load demo</Button>
        </Card>
        <Card>
          <h2 className="mb-3 text-sm font-medium">CSV upload</h2>
          <p className="mb-3 text-sm text-[var(--muted)]">Required columns: transaction_id, timestamp, source_account, destination_account, amount.</p>
          <input aria-label="Upload transaction CSV" type="file" accept=".csv,text/csv" onChange={(e) => void onUpload(e.target.files?.[0])} />
        </Card>
      </div>
      <Card className="mt-4">
        <h2 className="mb-3 text-sm font-medium">Loaded datasets</h2>
        {!datasets.length ? <p className="text-sm text-[var(--muted)]">No datasets loaded yet.</p> : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-[var(--muted)]"><tr><th className="py-2">Name</th><th>Rows</th><th>Accounts</th><th>Labels</th><th>Created</th></tr></thead>
              <tbody>
                {datasets.map((dataset) => (
                  <tr key={dataset.id} className="cursor-pointer border-t border-[var(--line)]" onClick={() => void refresh(dataset.id)}>
                    <td className="py-2">{dataset.name}{dataset.validation.ground_truth?.preset ? ` · ${String(dataset.validation.ground_truth.preset)}` : ""}</td>
                    <td>{dataset.row_count}</td>
                    <td>{dataset.account_count}</td>
                    <td>{dataset.label_status}</td>
                    <td>{formatLocal(dataset.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
      {selected && (
        <Card className="mt-4">
          <h2 className="mb-2 text-sm font-medium">Preview · {selected.name}</h2>
          {summary && <Banner tone={summary.includes("BLOCK") ? "warn" : "info"}>{summary}</Banner>}
          {(selected.validation.warnings ?? []).map((warning) => <Banner key={warning} tone="warn">{warning}</Banner>)}
          {(selected.validation.defaults_applied ?? []).map((item) => <Banner key={item}>{item}</Banner>)}
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead><tr>{columns.map((col) => <th key={col} className="py-2 pr-3 text-[var(--muted)]">{col === "result" ? "Result" : col}</th>)}</tr></thead>
              <tbody>
                {preview.map((row, idx) => (
                  <tr key={idx} className="border-t border-[var(--line)]">
                    {columns.map((col) => (
                      <td key={col} className={`py-1 pr-3 ${col === "result" ? (row.decision === "BLOCK" ? "risk-high" : "risk-low") : ""}`}>
                        {String(row[col] ?? "")}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}
    </div>
  )
}
