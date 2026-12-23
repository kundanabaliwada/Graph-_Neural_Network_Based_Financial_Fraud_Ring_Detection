import { useEffect, useState } from "react"
import { Link } from "react-router-dom"
import { api, type AlertItem } from "../lib/api"
import { MoneyPath } from "../components/MoneyPath"
import { formatLocal } from "../lib/format"
import { Banner, Button, Card, Input, PageHeader, Select, TextArea } from "../components/ui"

export function AlertsPage() {
  const [items, setItems] = useState<AlertItem[]>([])
  const [selected, setSelected] = useState<AlertItem | null>(null)
  const [query, setQuery] = useState("")
  const [status, setStatus] = useState("")
  const [sort, setSort] = useState("risk_score")
  const [notes, setNotes] = useState("")
  const [error, setError] = useState("")
  const [audit, setAudit] = useState<{ id: string; action: string; actor: string; notes: string; created_at: string }[]>([])

  async function refresh() {
    const params = new URLSearchParams({ sort, page_size: "50" })
    if (query) params.set("q", query)
    if (status) params.set("status", status)
    const latest = await api.latestRun()
    if (latest) params.set("run_id", latest.id)
    const data = await api.alerts(params.toString())
    setItems(data.items)
  }

  useEffect(() => {
    refresh().catch((err: Error) => setError(err.message))
    api.audit().then((data) => setAudit(data.items)).catch(() => undefined)
  }, [query, status, sort])

  async function openAlert(id: string) {
    const detail = await api.alert(id)
    setSelected(detail)
    setNotes(detail.notes ?? "")
  }

  async function decide(decision: "confirmed" | "dismissed") {
    if (!selected) return
    setError("")
    try {
      const updated = await api.decide(selected.id, decision, notes)
      await openAlert(updated.id)
      await refresh()
      const history = await api.audit()
      setAudit(history.items)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Decision failed")
    }
  }

  return (
    <div>
      <PageHeader title="Alerts and investigations" subtitle="Each alert keeps the risk score, evidence snapshot, and an immutable audit trail. Confirm or dismiss only after human review." />
      {error && <Banner tone="error">{error}</Banner>}
      <div className="mb-4 grid gap-3 md:grid-cols-3">
        <Input placeholder="Search account, ring, or alert id" value={query} onChange={(e) => setQuery(e.target.value)} />
        <Select value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="">All statuses</option>
          <option value="open">Open</option>
          <option value="confirmed">Confirmed</option>
          <option value="dismissed">Dismissed</option>
        </Select>
        <Select value={sort} onChange={(e) => setSort(e.target.value)}>
          <option value="risk_score">Sort by risk</option>
          <option value="created_at">Sort by time</option>
        </Select>
      </div>
      <div className="grid gap-4 lg:grid-cols-[1fr_380px]">
        <Card className="min-w-0">
          {!items.length ? <p className="text-sm text-[var(--muted)]">No alerts match this filter.</p> : (
            <div className="overflow-x-auto">
              <table className="w-full min-w-[40rem] text-left text-sm">
                <thead className="text-[var(--muted)]"><tr><th className="py-2 pr-3">Account</th><th className="pr-3">Ring</th><th className="pr-3">Result</th><th className="pr-3">Status</th><th>Opened</th></tr></thead>
                <tbody>
                  {items.map((item) => (
                    <tr key={item.id} className="cursor-pointer border-t border-[var(--line)]" onClick={() => void openAlert(item.id)}>
                      <td className="whitespace-nowrap py-2 pr-3">{item.account_id}</td>
                      <td className="whitespace-nowrap pr-3">{item.ring_id ?? "—"}</td>
                      <td className={`pr-3 ${item.decision === "BLOCK" ? "risk-high" : "risk-low"}`}>{item.message}</td>
                      <td className="pr-3">{item.status}{item.previously_reviewed ? " · previously reviewed" : ""}</td>
                      <td className="whitespace-nowrap">{formatLocal(item.created_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
        <Card className="min-w-0">
          {!selected ? <p className="text-sm text-[var(--muted)]">Select an alert to review evidence.</p> : (
            <div className="space-y-3 text-sm">
              <div className="text-lg font-medium">{selected.account_id}</div>
              {selected.previously_reviewed && selected.previous_alert_id && (
                <Banner>
                  Previously reviewed.{" "}
                  <button className="text-[var(--cyan)] underline" onClick={() => void openAlert(selected.previous_alert_id!)}>
                    Open earlier alert {selected.previous_alert_id}
                  </button>
                </Banner>
              )}
              {selected.history_hint && (
                <Banner tone="warn">
                  Earlier review on different transaction data: {selected.history_hint.status}
                  {selected.history_hint.notes ? ` · ${selected.history_hint.notes}` : ""}. This is a hint only.{" "}
                  <button className="text-[var(--cyan)] underline" onClick={() => void openAlert(selected.history_hint!.alert_id)}>
                    Open earlier alert {selected.history_hint.alert_id}
                  </button>
                </Banner>
              )}
              <div className={selected.decision === "BLOCK" ? "risk-high" : "risk-low"}>{selected.message}</div>
              <div>Score {selected.risk_score.toFixed(3)} · threshold {selected.threshold.toFixed(2)} · {selected.status}</div>
              <Banner tone="warn">{selected.evidence.disclaimer}</Banner>
              <ul className="list-disc space-y-1 pl-4 text-[var(--text-soft)]">
                {selected.evidence.reason_summaries.map((reason) => <li key={reason}>{reason}</li>)}
              </ul>
              {selected.evidence.feature_contributions?.length ? (
                <div>
                  <div className="mb-1 text-[var(--muted)]">Feature gaps versus the scored median</div>
                  {selected.evidence.feature_contributions.map((item) => (
                    <div key={item.feature}>{item.feature}: {item.value.toFixed(3)} vs {item.reference_median.toFixed(3)}</div>
                  ))}
                  <p className="text-xs text-[var(--muted)]">{selected.evidence.explanation_note}</p>
                </div>
              ) : null}
              <div>Related accounts: {selected.evidence.related_accounts.join(", ") || "—"}</div>
              <div>Ring members: {selected.evidence.ring_accounts.join(", ") || "—"}</div>
              <div>
                <div className="mb-1 text-[var(--muted)]">Shared devices</div>
                {selected.evidence.shared_devices.length ? selected.evidence.shared_devices.map((device) => (
                  <div key={device.device_id}>{device.device_id}: {device.accounts.join(", ")}</div>
                )) : <div>None recorded</div>}
              </div>
              <div>
                <div className="mb-1 text-[var(--muted)]">Money path</div>
                <MoneyPath steps={selected.evidence.suspicious_paths} />
              </div>
              <Link className="text-[var(--cyan)]" to={`/explorer?run=${selected.run_id}&ring=${selected.ring_id ?? ""}&account=${selected.account_id}`}>View in Explorer</Link>
              <TextArea rows={3} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Investigator notes" />
              <div className="flex gap-2">
                <Button onClick={() => void decide("confirmed")}>Confirm</Button>
                <Button variant="danger" onClick={() => void decide("dismissed")}>Dismiss</Button>
                <Button variant="ghost" onClick={() => selected && void api.note(selected.id, notes).then(() => openAlert(selected.id))}>Save note</Button>
              </div>
              <div>
                <div className="mb-1 text-[var(--muted)]">Audit timeline</div>
                {(selected.audit ?? []).map((event) => (
                  <div key={event.id} className="border-t border-[var(--line)] py-2 text-xs">
                    {formatLocal(event.created_at)} · {event.action} · {event.actor}
                    {event.notes ? ` · ${event.notes}` : ""}
                  </div>
                ))}
              </div>
            </div>
          )}
        </Card>
      </div>
      <Card className="mt-4">
        <h2 className="mb-2 text-sm font-medium">Recent audit history</h2>
        {audit.slice(0, 12).map((event) => (
          <div key={event.id} className="border-t border-[var(--line)] py-2 text-xs text-[var(--text-soft)]">
            {formatLocal(event.created_at)} · {event.action} · {event.actor} {event.notes}
          </div>
        ))}
      </Card>
    </div>
  )
}
