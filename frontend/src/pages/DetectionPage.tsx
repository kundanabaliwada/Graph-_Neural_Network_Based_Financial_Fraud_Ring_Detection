import { useEffect, useState } from "react"
import { Link } from "react-router-dom"
import { api, type Dataset, type DecisionItem, type DecisionPage, type Run } from "../lib/api"
import { formatLocal } from "../lib/format"
import { Banner, Button, Card, Input, PageHeader, Select } from "../components/ui"

function DecisionTable({ title, rows }: { title: string; rows: DecisionItem[] }) {
  return (
    <Card className="mt-4">
      <h2 className="mb-3 text-sm font-medium">{title}</h2>
      {!rows.length ? <p className="text-sm text-[var(--muted)]">No transactions in this result.</p> : (
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="text-[var(--muted)]"><tr><th className="py-2">Transaction</th><th>Path</th><th>Amount</th><th>Result</th></tr></thead>
            <tbody>
              {rows.map((item) => (
                <tr key={item.transaction_id} className="border-t border-[var(--line)]">
                  <td className="py-2">{item.transaction_id}</td>
                  <td>{item.source_account} → {item.destination_account}</td>
                  <td>{item.amount}</td>
                  <td className={item.decision === "BLOCK" ? "risk-high" : "risk-low"}>{item.message}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  )
}

export function DetectionPage() {
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [runs, setRuns] = useState<Run[]>([])
  const [datasetId, setDatasetId] = useState("")
  const [model, setModel] = useState("graphsage")
  const [threshold, setThreshold] = useState("")
  const [seed, setSeed] = useState(42)
  const [sourceRunId, setSourceRunId] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const [success, setSuccess] = useState("")
  const [decisions, setDecisions] = useState<DecisionPage | null>(null)

  async function loadDecisions(runId: string) {
    const verdicts = await api.decisions(runId)
    setDecisions(verdicts)
    return verdicts
  }

  async function refresh() {
    const [ds, rs] = await Promise.all([api.datasets(), api.runs()])
    setDatasets(ds)
    setRuns(rs)
    if (!datasetId && ds[0]) setDatasetId(ds[0].id)
    const latest = rs.find((run) => run.status === "succeeded")
    if (latest) await loadDecisions(latest.id)
  }

  useEffect(() => {
    refresh().catch((err: Error) => setError(err.message))
  }, [])

  async function run() {
    setBusy(true)
    setError("")
    setSuccess("")
    try {
      const parsed = threshold.trim() === "" ? null : Number(threshold)
      const result = await api.detect(datasetId, model, parsed, seed, sourceRunId || undefined)
      const verdicts = await loadDecisions(result.id)
      setSuccess(`Run ${result.id} finished. ${verdicts.summary}`)
      await refresh()
    } catch (err) {
      setError(err instanceof Error ? err.message : "Detection failed")
    } finally {
      setBusy(false)
    }
  }

  return (
    <div>
      <PageHeader title="Fraud detection" subtitle="Train on labeled data, or score a new file with a saved model, scaler, and threshold. BLOCK, HOLD, and ALLOW are review recommendations derived from account scores." />
      {error && <Banner tone="error">{error}</Banner>}
      {success && <Banner>{success} <Link className="text-[var(--cyan)]" to="/explorer">Open the ring explorer</Link></Banner>}
      <Card>
        {!datasets.length ? (
          <p className="text-sm text-[var(--muted)]">Load a dataset before running detection.</p>
        ) : (
          <div className="grid gap-4 md:grid-cols-2">
            <label className="text-sm">Dataset
              <Select className="mt-1" value={datasetId} onChange={(e) => setDatasetId(e.target.value)}>
                {datasets.map((dataset) => <option key={dataset.id} value={dataset.id}>{dataset.name} · {dataset.id}</option>)}
              </Select>
            </label>
            <label className="text-sm">Model
              <Select className="mt-1" value={model} onChange={(e) => setModel(e.target.value)}>
                <option value="graphsage">GraphSAGE</option>
                <option value="baseline">Random Forest baseline</option>
              </Select>
            </label>
            <label className="text-sm">Threshold override (optional)
              <Input className="mt-1" placeholder="Leave blank to use the validation-selected threshold" value={threshold} onChange={(e) => setThreshold(e.target.value)} />
            </label>
            <label className="text-sm">Seed
              <Input className="mt-1" type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} />
            </label>
            <label className="text-sm">Score with a saved run
              <Select className="mt-1" value={sourceRunId} onChange={(e) => setSourceRunId(e.target.value)}>
                <option value="">Train a new model</option>
                {runs.filter((run) => run.status === "succeeded" && !run.metrics?.scoring_only).map((run) => (
                  <option key={run.id} value={run.id}>{run.model_name} · {run.id}</option>
                ))}
              </Select>
            </label>
          </div>
        )}
        <Button className="mt-4" disabled={busy || !datasetId} onClick={() => void run()}>{busy ? "Training and scoring…" : "Run detection"}</Button>
      </Card>
      {decisions && (
        <>
          <div className="mt-4">
            <Banner tone={decisions.blocked ? "warn" : undefined}>{decisions.summary}</Banner>
          </div>
          <DecisionTable title="Fraud detected" rows={decisions.blocked_items} />
          <DecisionTable title="Held for investigation" rows={decisions.held_items ?? []} />
          <DecisionTable title="Allowed recommendations" rows={decisions.allowed_items} />
        </>
      )}
      <Card className="mt-4">
        <h2 className="mb-3 text-sm font-medium">Run history</h2>
        {!runs.length ? <p className="text-sm text-[var(--muted)]">No runs yet.</p> : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-[var(--muted)]"><tr><th className="py-2">Run</th><th>Model</th><th>Threshold</th><th>Seed</th><th>Status</th><th>Started</th></tr></thead>
              <tbody>
                {runs.map((run) => (
                  <tr key={run.id} className="cursor-pointer border-t border-[var(--line)]" onClick={() => void loadDecisions(run.id).catch((err: Error) => setError(err.message))}>
                    <td className="py-2 font-mono text-xs">{run.id}</td>
                    <td>{run.model_name}</td>
                    <td>{run.threshold.toFixed(2)}</td>
                    <td>{run.seed}</td>
                    <td>{run.status}{run.error ? ` · ${run.error}` : ""}</td>
                    <td>{formatLocal(run.created_at)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  )
}
