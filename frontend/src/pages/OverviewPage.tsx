import { useEffect, useState } from "react"
import { Link } from "react-router-dom"
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"
import { api } from "../lib/api"
import { formatLocal, formatMetric } from "../lib/format"
import { Banner, Button, Card, PageHeader, Skeleton } from "../components/ui"

type Overview = {
  accounts: number
  transactions: number
  flagged_accounts: number
  blocked_transactions: number
  held_transactions: number
  allowed_transactions: number
  pending_alerts: number
  decision_summary: string
  suspicious_rings: number
  model_status: string
  risk_distribution: { low: number; medium: number; high: number }
  recent_alerts: { id: string; account_id: string; risk_score: number; status: string; created_at: string; ring_id: string | null; decision: string; message: string }[]
  performance: { model_name: string; precision: number | null; recall: number | null; f1: number | null; pr_auc: number | null } | null
  comparison_chart: { model: string; precision: number | null; recall: number | null; f1: number | null; pr_auc: number | null }[]
  volume: { day: string; count: number; amount: number }[]
  high_risk_accounts: { account_id: string; risk_score: number }[]
  alert_status: { open: number; confirmed: number; dismissed: number }
  latest_runs: { id: string; model_name: string; status: string; created_at: string }[]
  dataset_status: { id: string; name: string; rows: number; label_status: string } | null
  disclaimer: string
}

function Counter({ value }: { value: number }) {
  const [shown, setShown] = useState(0)
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      setShown(value)
      return
    }
    let frame = 0
    const start = performance.now()
    const tick = (now: number) => {
      const progress = Math.min(1, (now - start) / 420)
      setShown(Math.round(value * progress))
      if (progress < 1) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [value])
  return <>{shown}</>
}

export function OverviewPage() {
  const [data, setData] = useState<Overview | null>(null)
  const [error, setError] = useState("")
  const [busy, setBusy] = useState(false)

  async function refresh() {
    setError("")
    try {
      setData((await api.overview()) as Overview)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to load overview")
    }
  }

  useEffect(() => {
    void refresh()
  }, [])

  async function runDemo() {
    setBusy(true)
    setError("")
    try {
      const dataset = await api.loadDemo(42)
      await api.detect(dataset.id, "graphsage", null, 42)
      await refresh()
    } catch (err) {
      setError(err instanceof Error ? err.message : "Demo workflow failed")
    } finally {
      setBusy(false)
    }
  }

  if (!data && !error) {
    return (
      <div className="grid gap-4 md:grid-cols-3">
        <Skeleton />
        <Skeleton />
        <Skeleton />
      </div>
    )
  }

  const risk = data ? [
    { name: "Low", count: data.risk_distribution.low },
    { name: "Medium", count: data.risk_distribution.medium },
    { name: "High", count: data.risk_distribution.high },
  ] : []
  const decisions = data ? [
    { name: "ALLOW", count: data.allowed_transactions },
    { name: "HOLD", count: data.held_transactions },
    { name: "BLOCK", count: data.blocked_transactions },
  ] : []
  const alerts = data ? [
    { name: "Open", count: data.alert_status?.open ?? 0 },
    { name: "Confirmed", count: data.alert_status?.confirmed ?? 0 },
    { name: "Dismissed", count: data.alert_status?.dismissed ?? 0 },
  ] : []

  return (
    <div>
      <PageHeader
        title="Overview"
        subtitle="Live counts from the latest stored dataset and detection run. Scores are investigation leads, not payment authorizations."
        action={<Button onClick={() => void runDemo()} disabled={busy}>{busy ? "Running demo…" : "Load demo and run GraphSAGE"}</Button>}
      />
      {error && <Banner tone="error">{error}</Banner>}
      <Banner>{data?.disclaimer}</Banner>
      {data?.decision_summary && <Banner tone={data.blocked_transactions ? "warn" : "info"}>{data.decision_summary}</Banner>}
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {[
          ["Total accounts", data?.accounts ?? 0],
          ["Total transactions", data?.transactions ?? 0],
          ["Suspicious accounts", data?.flagged_accounts ?? 0],
          ["Potential fraud rings", data?.suspicious_rings ?? 0],
          ["Pending alerts", data?.pending_alerts ?? 0],
          ["Blocked recommendations", data?.blocked_transactions ?? 0],
        ].map(([label, value]) => (
          <Card key={String(label)}>
            <div className="text-xs uppercase tracking-wide text-[var(--muted)]">{label}</div>
            <div className="mt-2 text-2xl font-semibold"><Counter value={Number(value)} /></div>
          </Card>
        ))}
      </div>
      <div className="mt-4 flex flex-wrap gap-3 text-sm">
        <Link className="text-[var(--cyan)]" to="/data">Open data management</Link>
        <Link className="text-[var(--cyan)]" to="/monitor">Open transaction monitor</Link>
        <Link className="text-[var(--cyan)]" to="/cases">Open investigation cases</Link>
        <Link className="text-[var(--cyan)]" to="/assistant">Ask NeuroTrace AI</Link>
      </div>
      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Card>
          <h2 className="mb-3 text-sm font-medium">Review recommendations</h2>
          {!data || data.transactions === 0 ? <p className="text-sm text-[var(--muted)]">Load a dataset and run detection to populate live decisions.</p> : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={decisions}>
                  <CartesianGrid stroke="var(--line)" />
                  <XAxis dataKey="name" stroke="var(--muted)" />
                  <YAxis stroke="var(--muted)" allowDecimals={false} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#3ec6d8" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>
        <Card>
          <h2 className="mb-3 text-sm font-medium">Risk distribution</h2>
          {!data || data.accounts === 0 ? <p className="text-sm text-[var(--muted)]">No scored accounts yet.</p> : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={risk}>
                  <XAxis dataKey="name" stroke="var(--muted)" />
                  <YAxis stroke="var(--muted)" allowDecimals={false} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#4d8dff" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>
        <Card>
          <h2 className="mb-3 text-sm font-medium">Transaction volume</h2>
          {!data?.volume?.length ? <p className="text-sm text-[var(--muted)]">No transaction dates are stored yet.</p> : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data.volume}>
                  <XAxis dataKey="day" stroke="var(--muted)" />
                  <YAxis stroke="var(--muted)" allowDecimals={false} />
                  <Tooltip />
                  <Line type="monotone" dataKey="count" stroke="#3ec6d8" dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>
        <Card>
          <h2 className="mb-3 text-sm font-medium">GraphSAGE vs Random Forest</h2>
          {!data?.comparison_chart?.length ? <p className="text-sm text-[var(--muted)]">{data?.model_status === "succeeded" ? "This run has no held-out comparison." : "No completed labeled run yet."}</p> : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={data.comparison_chart}>
                  <XAxis dataKey="model" stroke="var(--muted)" />
                  <YAxis stroke="var(--muted)" domain={[0, 1]} />
                  <Tooltip />
                  <Legend />
                  <Bar dataKey="precision" fill="#3ec6d8" />
                  <Bar dataKey="recall" fill="#4d8dff" />
                  <Bar dataKey="pr_auc" fill="#e0a15a" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
          {data?.performance && (
            <p className="mt-2 text-xs text-[var(--muted)]">
              Latest model {data.performance.model_name}: precision {formatMetric(data.performance.precision)}, recall {formatMetric(data.performance.recall)}, F1 {formatMetric(data.performance.f1)}.
            </p>
          )}
        </Card>
      </div>
      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <Card>
          <h2 className="mb-2 text-sm font-medium">Alert status</h2>
          {alerts.map((item) => <div key={item.name} className="flex justify-between text-sm"><span>{item.name}</span><span>{item.count}</span></div>)}
        </Card>
        <Card>
          <h2 className="mb-2 text-sm font-medium">Highest-risk accounts</h2>
          {!data?.high_risk_accounts?.length ? <p className="text-sm text-[var(--muted)]">No scores yet.</p> : data.high_risk_accounts.map((item) => (
            <div key={item.account_id} className="flex justify-between text-sm"><span>{item.account_id}</span><span>{item.risk_score.toFixed(3)}</span></div>
          ))}
        </Card>
        <Card>
          <h2 className="mb-2 text-sm font-medium">Dataset and runs</h2>
          <p className="text-sm">{data?.dataset_status ? `${data.dataset_status.name} · ${data.dataset_status.rows} rows · ${data.dataset_status.label_status}` : "No dataset loaded."}</p>
          {(data?.latest_runs ?? []).map((run) => (
            <div key={run.id} className="mt-1 text-xs text-[var(--muted)]">{run.model_name} · {run.status} · {formatLocal(run.created_at)}</div>
          ))}
        </Card>
      </div>
      <Card className="mt-4">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-medium">Recent alerts</h2>
          <Link className="text-sm text-[var(--cyan)]" to="/alerts">Open alerts</Link>
        </div>
        {!data?.recent_alerts.length ? (
          <p className="text-sm text-[var(--muted)]">No alerts yet. Start with the demo workflow.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="text-[var(--muted)]">
                <tr><th className="py-2">Account</th><th>Ring</th><th>Result</th><th>Status</th><th>Opened</th></tr>
              </thead>
              <tbody>
                {data.recent_alerts.map((alert) => (
                  <tr key={alert.id} className="border-t border-[var(--line)]">
                    <td className="py-2">{alert.account_id}</td>
                    <td>{alert.ring_id ?? "—"}</td>
                    <td className={alert.decision === "BLOCK" ? "risk-high" : "risk-low"}>{alert.message}</td>
                    <td>{alert.status}</td>
                    <td>{formatLocal(alert.created_at)}</td>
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
