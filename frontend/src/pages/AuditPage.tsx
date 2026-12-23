import { useEffect, useState } from "react"
import { api } from "../lib/api"
import { formatLocal } from "../lib/format"
import { Banner, Button, Card, PageHeader, Skeleton } from "../components/ui"

type AuditItem = { id: string; action: string; actor: string; notes: string; created_at: string; alert_id: string | null; run_id: string | null }

export function AuditPage() {
  const [items, setItems] = useState<AuditItem[]>([])
  const [page, setPage] = useState(1)
  const [total, setTotal] = useState(0)
  const [error, setError] = useState("")
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    setLoading(true)
    api.audit(page).then((payload) => {
      setItems(payload.items)
      setTotal(payload.total ?? payload.items.length)
    }).catch((err: Error) => setError(err.message)).finally(() => setLoading(false))
  }, [page])

  return (
    <div>
      <PageHeader title="Audit logs" subtitle="Case reviews, notes, and alert decisions are recorded here. The log is a review trail, not a finding of guilt." />
      {error && <Banner tone="error">{error}</Banner>}
      {loading ? <Skeleton className="h-64" /> : (
        <Card>
          {!items.length ? <p className="text-sm text-[var(--muted)]">No audit events yet.</p> : (
            <div className="space-y-2">
              {items.map((item) => (
                <div key={item.id} className="border-t border-[var(--line)] py-2 text-sm">
                  <div>{formatLocal(item.created_at)} · {item.action} · {item.actor}</div>
                  <div className="text-[var(--muted)]">{item.notes || "No note"} {item.alert_id ? `· alert ${item.alert_id}` : ""} {item.run_id ? `· run ${item.run_id}` : ""}</div>
                </div>
              ))}
            </div>
          )}
          <div className="mt-3 flex gap-2">
            <Button variant="ghost" disabled={page <= 1} onClick={() => setPage((value) => value - 1)}>Previous</Button>
            <Button variant="ghost" disabled={page * 30 >= total} onClick={() => setPage((value) => value + 1)}>Next</Button>
          </div>
        </Card>
      )}
    </div>
  )
}
