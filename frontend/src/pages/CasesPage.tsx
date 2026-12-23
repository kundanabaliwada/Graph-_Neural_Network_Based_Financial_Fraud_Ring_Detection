import { useEffect, useState } from "react"
import { Link } from "react-router-dom"
import { api, type InvestigationCase } from "../lib/api"
import { formatLocal } from "../lib/format"
import { Banner, Button, Card, Input, PageHeader, Select, TextArea } from "../components/ui"
import { MoneyPath } from "../components/MoneyPath"

type CaseSummary = { ring_id: string; run_id: string; size: number; open_alerts: number; reviewed_alerts: number }
type CaseDetail = {
  ring_id: string
  run_id: string
  classification?: string
  ring_risk_score?: number | null
  finding?: string
  money_moved: number
  cashout_note: string
  disclaimer: string
  members: { account_id: string; risk_score: number | null; alert_id: string | null; status: string; notes: string }[]
  timeline: { transaction_id: string; timestamp: string; source_account: string; destination_account: string; amount: number }[]
  shared_devices: { device_id: string; accounts: string[] }[]
  likely_cashout: { account_id: string; outbound_amount: number }[]
}

export function CasesPage() {
  const [runId, setRunId] = useState("")
  const [cases, setCases] = useState<CaseSummary[]>([])
  const [selected, setSelected] = useState<CaseDetail | null>(null)
  const [overrides, setOverrides] = useState<Record<string, string>>({})
  const [notes, setNotes] = useState("")
  const [error, setError] = useState("")
  const [records, setRecords] = useState<InvestigationCase[]>([])
  const [assignee, setAssignee] = useState("")

  useEffect(() => {
    api.latestRun().then((run) => {
      if (run) setRunId(run.id)
    }).catch((err: Error) => setError(err.message))
  }, [])

  useEffect(() => {
    if (!runId) return
    Promise.all([api.cases(runId), api.investigationCases()]).then(([data, stored]) => {
      setCases(data.items)
      setRecords(stored.items)
      if (data.items[0]) void openCase(data.items[0].ring_id, stored.items)
      else setSelected(null)
    }).catch((err: Error) => setError(err.message))
  }, [runId])

  async function openCase(ringId: string, stored = records) {
    const detail = await api.caseDetail(runId, ringId)
    setSelected(detail)
    setOverrides({})
    const next = stored.find((item) => item.ring_id === ringId)
    setNotes(next?.notes ?? "")
    setAssignee(next?.assignee ?? "")
  }

  const record = records.find((item) => item.ring_id === selected?.ring_id)

  async function saveCase(status?: string) {
    if (!record) return
    setError("")
    try {
      await api.updateCase(record.id, { status, assignee, notes })
      const stored = await api.investigationCases()
      setRecords(stored.items)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not update the case")
    }
  }

  async function decide(decision: "confirmed" | "dismissed") {
    if (!selected) return
    setError("")
    try {
      const cleaned = Object.fromEntries(Object.entries(overrides).filter(([, value]) => value))
      const updated = await api.decideCase(selected.run_id, selected.ring_id, decision, notes, cleaned)
      if (record) await api.updateCase(record.id, { status: decision, assignee, notes })
      setSelected(updated)
      const data = await api.cases(runId)
      setCases(data.items)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Case decision failed")
    }
  }

  return (
    <div>
      <PageHeader title="Investigation cases" subtitle="Review one connected group on a single screen. A high ring score is an investigative lead, not a confirmed fraud ring. Cash-out accounts are an inference." />
      {error && <Banner tone="error">{error}</Banner>}
      {!runId && <Banner>Run detection before opening a ring case.</Banner>}
      <div className="mb-4 flex flex-wrap gap-2">
        {cases.map((item) => (
          <Button key={item.ring_id} variant={selected?.ring_id === item.ring_id ? "primary" : "ghost"} onClick={() => void openCase(item.ring_id)}>
            {item.ring_id} · {item.size} {item.size === 1 ? "account" : "accounts"} · {item.open_alerts} open
          </Button>
        ))}
      </div>
      {!cases.length && runId && <Banner>No ring cases on this run. Single-account alerts remain available.</Banner>}
      {selected && (
        <div className="grid gap-4 lg:grid-cols-[1.2fr_0.8fr]">
          <Card className="min-w-0">
            <h2 className="mb-2 text-lg font-medium">{selected.ring_id}</h2>
            <p className="mb-2 text-sm text-[var(--muted)]">
              {record?.id ?? "Case record pending"} · {selected.classification ?? "connected_community"} · risk {selected.ring_risk_score == null ? "unscored" : selected.ring_risk_score.toFixed(3)} · {record?.status ?? "open"}
            </p>
            {record && <p className="mb-2 text-xs text-[var(--muted)]">Opened {formatLocal(record.created_at)} · updated {formatLocal(record.updated_at)}</p>}
            <Banner tone="warn">{selected.finding ?? selected.disclaimer}</Banner>
            <Banner tone="warn">{selected.disclaimer}</Banner>
            <p className="mb-3 text-sm">Money moved inside the ring: {selected.money_moved.toFixed(2)}</p>
            <div className="mb-4 overflow-x-auto">
            <table className="w-full min-w-[32rem] text-left text-sm">
              <thead className="text-[var(--muted)]"><tr><th className="py-2 pr-3">Account</th><th className="pr-3">Score</th><th className="pr-3">Status</th><th>Override</th></tr></thead>
              <tbody>
                {selected.members.map((member) => (
                  <tr key={member.account_id} className="border-t border-[var(--line)]">
                    <td className="whitespace-nowrap py-2 pr-3">{member.account_id}</td>
                    <td className="pr-3">{member.risk_score == null ? "—" : member.risk_score.toFixed(3)}</td>
                    <td className="pr-3">{member.status}</td>
                    <td>
                      <Select value={overrides[member.account_id] ?? ""} onChange={(e) => setOverrides((current) => ({ ...current, [member.account_id]: e.target.value }))}>
                        <option value="">Use case decision</option>
                        <option value="confirmed">Confirm</option>
                        <option value="dismissed">Dismiss</option>
                      </Select>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            </div>
            <Input className="mb-2" placeholder="Assigned investigator" value={assignee} onChange={(e) => setAssignee(e.target.value)} />
            <TextArea rows={3} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Investigation notes" />
            <div className="mt-3 flex flex-wrap gap-2">
              <Button variant="ghost" onClick={() => void saveCase("under_investigation")}>Mark under investigation</Button>
              <Button variant="ghost" onClick={() => void saveCase()}>Save assignment and notes</Button>
              <Button onClick={() => void decide("confirmed")}>Confirm suspicious activity</Button>
              <Button variant="danger" onClick={() => void decide("dismissed")}>Dismiss false positive</Button>
              <Button variant="ghost" onClick={() => void saveCase("closed")}>Close case</Button>
              <Link className="self-center text-sm text-[var(--cyan)]" to={`/explorer?run=${selected.run_id}&ring=${selected.ring_id}`}>View in Explorer</Link>
            </div>
          </Card>
          <div className="min-w-0 space-y-4">
            <Card className="min-w-0">
              <h2 className="mb-2 text-sm font-medium">Shared devices</h2>
              {selected.shared_devices.length ? selected.shared_devices.map((device) => (
                <div key={device.device_id} className="text-sm">{device.device_id}: {device.accounts.join(", ")}</div>
              )) : <p className="text-sm text-[var(--muted)]">No shared device inside this ring.</p>}
            </Card>
            <Card className="min-w-0">
              <h2 className="mb-2 text-sm font-medium">Likely cash-out</h2>
              <Banner tone="warn">{selected.cashout_note}</Banner>
              {selected.likely_cashout.map((item) => (
                <div key={item.account_id} className="text-sm">{item.account_id} · outbound {item.outbound_amount.toFixed(2)}</div>
              ))}
            </Card>
            <Card className="min-w-0">
              <h2 className="mb-2 text-sm font-medium">Money path</h2>
              <MoneyPath steps={selected.timeline} />
            </Card>
            <Card className="min-w-0">
              <h2 className="mb-2 text-sm font-medium">Timeline</h2>
              <div className="max-h-80 space-y-1 overflow-auto text-xs">
                {selected.timeline.map((step) => (
                  <div key={step.transaction_id}>{step.timestamp} · {step.source_account} → {step.destination_account} · {step.amount}</div>
                ))}
              </div>
            </Card>
          </div>
        </div>
      )}
    </div>
  )
}
