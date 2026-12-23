import { useEffect, useState } from "react"
import { api, type Run } from "../lib/api"
import { Banner, Button, Card, Input, PageHeader, Select, Skeleton } from "../components/ui"

type MonitorRow = {
  transaction_id: string
  source_account: string
  destination_account: string
  amount: number
  timestamp: string
  risk_score: number
  decision: string
  message: string
  reason: string
}

export function MonitorPage() {
  const [runs, setRuns] = useState<Run[]>([])
  const [runId, setRunId] = useState("")
  const [query, setQuery] = useState("")
  const [decision, setDecision] = useState("")
  const [start, setStart] = useState("")
  const [end, setEnd] = useState("")
  const [page, setPage] = useState(1)
  const [total, setTotal] = useState(0)
  const [rows, setRows] = useState<MonitorRow[]>([])
  const [selected, setSelected] = useState<MonitorRow | null>(null)
  const [note, setNote] = useState("")
  const [error, setError] = useState("")
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    api.runs().then((items) => {
      const succeeded = items.filter((item) => item.status === "succeeded")
      setRuns(succeeded)
      if (succeeded[0]) setRunId(succeeded[0].id)
    }).catch((err: Error) => setError(err.message))
  }, [])

  useEffect(() => {
    if (!runId) return
    setLoading(true)
    const params = new URLSearchParams({ page: String(page), page_size: "20" })
    if (query) params.set("q", query)
    if (decision) params.set("decision", decision)
    if (start) params.set("start", start)
    if (end) params.set("end", end)
    api.monitor(runId, params).then((payload) => {
      setRows(payload.items)
      setTotal(payload.total)
      setNote(payload.note)
    }).catch((err: Error) => setError(err.message)).finally(() => setLoading(false))
  }, [runId, query, decision, start, end, page])

  return (
    <div>
      <PageHeader title="Transaction monitor" subtitle="Review stored transactions against account risk scores. This page does not intercept live bank payments." />
      {error && <Banner tone="error">{error}</Banner>}
      {note && <Banner>{note}</Banner>}
      {!runs.length && <Banner>Run detection before monitoring transactions.</Banner>}
      <div className="mb-4 grid gap-3 md:grid-cols-3 xl:grid-cols-6">
        <Select value={runId} onChange={(event) => { setRunId(event.target.value); setPage(1) }}>
          {runs.map((run) => <option key={run.id} value={run.id}>{run.model_name} · {run.id}</option>)}
        </Select>
        <Input placeholder="Search id or account" value={query} onChange={(event) => { setQuery(event.target.value); setPage(1) }} />
        <Select value={decision} onChange={(event) => { setDecision(event.target.value); setPage(1) }}>
          <option value="">All decisions</option>
          <option value="BLOCK">BLOCK</option>
          <option value="HOLD">HOLD</option>
          <option value="ALLOWED">ALLOW</option>
        </Select>
        <Input type="date" value={start} onChange={(event) => { setStart(event.target.value); setPage(1) }} />
        <Input type="date" value={end} onChange={(event) => { setEnd(event.target.value ? `${event.target.value}T23:59:59` : ""); setPage(1) }} />
        <div className="self-center text-sm text-[var(--muted)]">{total} matching transactions</div>
      </div>
      {loading ? <Skeleton className="h-64" /> : (
        <Card>
          {!rows.length ? <p className="text-sm text-[var(--muted)]">No transactions match these filters.</p> : (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[48rem] text-left text-sm">
                <thead className="text-[var(--muted)]">
                  <tr><th className="py-2">Transaction</th><th>Path</th><th>Amount</th><th>Time</th><th>Score</th><th>Decision</th></tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <tr key={row.transaction_id} className="cursor-pointer border-t border-[var(--line)]" onClick={() => setSelected(row)}>
                      <td className="py-2">{row.transaction_id}</td>
                      <td>{row.source_account} → {row.destination_account}</td>
                      <td>{row.amount}</td>
                      <td>{row.timestamp}</td>
                      <td>{row.risk_score.toFixed(3)}</td>
                      <td className={row.decision === "BLOCK" ? "risk-high" : row.decision === "HOLD" ? "risk-mid" : "risk-low"}>{row.decision === "ALLOWED" ? "ALLOW" : row.decision}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <div className="mt-3 flex gap-2">
            <Button variant="ghost" disabled={page <= 1} onClick={() => setPage((value) => value - 1)}>Previous</Button>
            <Button variant="ghost" disabled={page * 20 >= total} onClick={() => setPage((value) => value + 1)}>Next</Button>
          </div>
        </Card>
      )}
      {selected && (
        <Card className="mt-4">
          <h2 className="mb-2 text-sm font-medium">Transaction details</h2>
          <p className="text-sm">{selected.transaction_id}</p>
          <p className="text-sm">{selected.source_account} → {selected.destination_account}</p>
          <p className="text-sm">Amount {selected.amount} · {selected.timestamp}</p>
          <p className={`text-sm ${selected.decision === "BLOCK" ? "risk-high" : selected.decision === "HOLD" ? "risk-mid" : "risk-low"}`}>{selected.message}</p>
          <p className="mt-2 text-sm text-[var(--text-soft)]">{selected.reason}</p>
          <Button className="mt-3" variant="ghost" onClick={() => setSelected(null)}>Close details</Button>
        </Card>
      )}
    </div>
  )
}
