import { useEffect, useRef, useState } from "react"
import { useSearchParams } from "react-router-dom"
import cytoscape, { type Core, type ElementDefinition } from "cytoscape"
import { api, type GraphPayload, type Run } from "../lib/api"
import { Banner, Card, Input, PageHeader, Select } from "../components/ui"

export function ExplorerPage() {
  const container = useRef<HTMLDivElement>(null)
  const cyRef = useRef<Core | null>(null)
  const [runs, setRuns] = useState<Run[]>([])
  const [runId, setRunId] = useState("")
  const [ringId, setRingId] = useState("")
  const [minAmount, setMinAmount] = useState("")
  const [minRisk, setMinRisk] = useState("")
  const [search, setSearch] = useState("")
  const [start, setStart] = useState("")
  const [end, setEnd] = useState("")
  const [edgeType, setEdgeType] = useState("")
  const [types, setTypes] = useState("account,device,beneficiary")
  const [graph, setGraph] = useState<GraphPayload | null>(null)
  const [selected, setSelected] = useState<Record<string, unknown> | null>(null)
  const [error, setError] = useState("")
  const [searchParams] = useSearchParams()
  const focusAccount = searchParams.get("account") ?? ""

  useEffect(() => {
    api.runs().then((rows) => {
      const succeeded = rows.filter((row) => row.status === "succeeded")
      setRuns(succeeded)
      const requested = searchParams.get("run")
      if (requested && succeeded.some((row) => row.id === requested)) setRunId(requested)
      else if (succeeded[0]) setRunId(succeeded[0].id)
      const requestedRing = searchParams.get("ring")
      if (requestedRing) setRingId(requestedRing)
    }).catch((err: Error) => setError(err.message))
  }, [searchParams])

  useEffect(() => {
    if (!runId || !focusAccount) return
    api.account(runId, focusAccount).then((detail) => {
      const account = detail.account as { message?: string; decision?: string } | undefined
      setSelected({ id: `account:${focusAccount}`, label: focusAccount, type: "account", message: account?.message, decision: account?.decision, detail })
    }).catch(() => undefined)
  }, [runId, focusAccount])

  useEffect(() => {
    if (!graph || focusAccount || !ringId) return
    const ring = graph.rings_summary.find((item) => item.ring_id === ringId)
    if (!ring) return
    setSelected({
      type: "ring",
      label: ring.ring_id,
      ring_id: ring.ring_id,
      message: `${ring.size} accounts in this ring`,
      detail: { transactions: [] },
    })
  }, [graph, focusAccount, ringId])

  useEffect(() => {
    if (!runId) return
    const params = new URLSearchParams()
    if (ringId) params.set("ring_id", ringId)
    if (minAmount) params.set("min_amount", minAmount)
    if (minRisk) params.set("min_risk", minRisk)
    if (start) params.set("start", start)
    if (end) params.set("end", `${end}T23:59:59`)
    if (types) params.set("node_types", types)
    api.graph(runId, params).then(setGraph).catch((err: Error) => setError(err.message))
  }, [runId, ringId, minAmount, minRisk, start, end, types])

  useEffect(() => {
    if (!container.current || !graph) return
    const elements: ElementDefinition[] = [
      ...graph.nodes.map((node) => ({
        data: {
          id: node.id,
          label: node.label,
          type: node.type,
          risk: node.risk_score ?? 0,
          flagged: node.flagged ? 1 : 0,
          decision: node.decision ?? "",
          message: node.message ?? "",
        },
      })),
      ...graph.edges.filter((edge) => !edgeType || edge.type === edgeType).map((edge) => ({
        data: {
          id: edge.id,
          source: edge.source,
          target: edge.target,
          label: edge.type,
          amount: edge.amount,
          timestamp: edge.timestamp,
          transaction_id: edge.transaction_id,
          decision: edge.decision ?? "",
          message: edge.message ?? "",
        },
      })),
    ]
    cyRef.current?.destroy()
    const cy = cytoscape({
      container: container.current,
      elements,
      style: [
        {
          selector: "node",
          style: {
            label: "data(label)",
            color: "#e7eef8",
            "font-size": 9,
            "text-wrap": "ellipsis",
            "text-max-width": "70px",
            "background-color": (ele: { data: (key: string) => string }) => {
              if (ele.data("type") === "device") return "#4d8dff"
              if (ele.data("type") === "beneficiary") return "#a78bfa"
              if (ele.data("type") === "transaction") return "#8ea0b8"
              const risk = Number(ele.data("risk") || 0)
              if (risk >= 0.75) return "#e06a6a"
              if (risk >= 0.4) return "#e0a15a"
              return "#5dcaa5"
            },
            width: (ele: { data: (key: string) => string }) => (ele.data("type") === "account" ? 28 : 18),
            height: (ele: { data: (key: string) => string }) => (ele.data("type") === "account" ? 28 : 18),
            "border-width": (ele: { data: (key: string) => number }) => (ele.data("flagged") ? 3 : 1),
            "border-color": (ele: { data: (key: string) => number }) => (ele.data("flagged") ? "#e06a6a" : "#1e3a5f"),
          },
        },
        {
          selector: "edge",
          style: {
            width: 1.4,
            "line-color": "#35567c",
            "target-arrow-color": "#35567c",
            "target-arrow-shape": "triangle",
            "curve-style": "bezier",
            "font-size": 7,
            color: "#93a8c3",
          },
        },
      ],
      layout: { name: "cose", animate: false, padding: 20 },
    })
    cy.on("tap", "node, edge", (event) => {
      setSelected(event.target.data())
      const accountId = String(event.target.data("label") ?? "")
      if (event.target.data("type") === "account" && runId) {
        api.account(runId, accountId).then((detail) => setSelected({ ...event.target.data(), detail })).catch(() => undefined)
      }
    })
    cyRef.current = cy
    if (search) {
      const match = cy.nodes().filter((node) => String(node.data("label")).toLowerCase().includes(search.toLowerCase()))
      if (match.length) {
        cy.elements().not(match).not(match.neighborhood()).style("opacity", 0.18)
        cy.fit(match, 40)
      }
    }
    return () => {
      cy.destroy()
    }
  }, [graph, runId, search, edgeType])

  return (
    <div>
      <PageHeader title="Fraud ring explorer" subtitle="Inspect accounts, devices, beneficiaries, and transfers. Flagged accounts are outlined. Select a node or edge to open its evidence." />
      {error && <Banner tone="error">{error}</Banner>}
      {!runs.length && <Banner>Run detection before exploring a graph.</Banner>}
      <div className="mb-4 grid gap-3 md:grid-cols-4">
        <Input placeholder="Search account" value={search} onChange={(e) => setSearch(e.target.value)} />
        <Input placeholder="Minimum risk" value={minRisk} onChange={(e) => setMinRisk(e.target.value)} />
        <Input type="date" value={start} onChange={(e) => setStart(e.target.value)} />
        <Input type="date" value={end} onChange={(e) => setEnd(e.target.value)} />
        <Select value={edgeType} onChange={(e) => setEdgeType(e.target.value)}>
          <option value="">All relationships</option>
          <option value="TRANSFER">Transfers</option>
          <option value="USED_DEVICE">Shared devices</option>
          <option value="LINKED_BENEFICIARY">Beneficiaries</option>
        </Select>
        <Select value={runId} onChange={(e) => setRunId(e.target.value)}>
          {runs.map((run) => <option key={run.id} value={run.id}>{run.model_name} · {run.id}</option>)}
        </Select>
        <Select value={ringId} onChange={(e) => setRingId(e.target.value)}>
          <option value="">All flagged components</option>
          {(graph?.rings_summary ?? []).map((ring) => <option key={ring.ring_id} value={ring.ring_id}>{ring.ring_id} · {ring.size} accounts</option>)}
        </Select>
        <Select value={types} onChange={(e) => setTypes(e.target.value)}>
          <option value="account,device,beneficiary">Accounts, devices, beneficiaries</option>
          <option value="account,device,beneficiary,transaction">Include transaction nodes</option>
          <option value="account">Accounts only</option>
        </Select>
        <Input placeholder="Minimum amount" value={minAmount} onChange={(e) => setMinAmount(e.target.value)} />
      </div>
      <div className="mb-3 flex flex-wrap gap-3 text-xs text-[var(--muted)]">
        <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-[#e06a6a]" />High-risk account</span>
        <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-[#e0a15a]" />Medium-risk account</span>
        <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-[#5dcaa5]" />Low-risk account</span>
        <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-[#4d8dff]" />Device</span>
        <span><span className="mr-1 inline-block h-2 w-2 rounded-full bg-[#a78bfa]" />Beneficiary</span>
      </div>
      {graph && "truncated" in graph && (graph as { truncated?: boolean }).truncated ? <Banner tone="warn">The graph was limited to 400 nodes. Filter by ring, risk, or time to inspect a smaller neighborhood.</Banner> : null}
      <div className="grid gap-4 lg:grid-cols-[1fr_320px]">
        <div ref={container} className="h-[620px] rounded-xl border border-[var(--line)] bg-[var(--bg-elev)]" />
        <Card>
          <h2 className="mb-2 text-sm font-medium">Selection</h2>
          {!selected ? <p className="text-sm text-[var(--muted)]">Click a node or edge.</p> : (
            <div className="space-y-2 text-sm">
              {typeof selected.message === "string" && selected.message ? (
                <div className={selected.decision === "BLOCK" ? "risk-high" : "risk-low"}>{selected.message}</div>
              ) : (
                <p className="text-[var(--muted)]">Select an account or a transfer to see whether fraud was detected.</p>
              )}
              <div>Selected {String(selected.type ?? (selected.source ? "transfer" : "item"))}</div>
              <div>{String(selected.label ?? selected.id ?? "")}</div>
              {selected.type === "ring" && graph ? <div>Accounts {(graph.rings_summary.find((ring) => ring.ring_id === selected.ring_id)?.accounts ?? []).join(", ")}</div> : null}
              {selected.risk != null && <div>Score {Number(selected.risk).toFixed(3)}</div>}
              {selected.source ? <div>{String(selected.source)} → {String(selected.target)}</div> : null}
              {selected.amount != null && <div>Amount {String(selected.amount)}</div>}
              {selected.timestamp ? <div>Time {String(selected.timestamp)}</div> : null}
              {selected.transaction_id ? <div>Transaction {String(selected.transaction_id)}</div> : null}
              {selected.ring_id ? <div>Ring {String(selected.ring_id)}</div> : null}
              {selected.detail && typeof selected.detail === "object" ? (
                <div className="space-y-1 text-xs text-[var(--text-soft)]">
                  {Array.isArray((selected.detail as { transactions?: { transaction_id: string; message: string }[] }).transactions)
                    ? (selected.detail as { transactions: { transaction_id: string; source_account: string; destination_account: string; message: string }[] }).transactions.slice(0, 6).map((item) => (
                      <div key={item.transaction_id}>{item.transaction_id} · {item.source_account} → {item.destination_account} · {item.message}</div>
                    ))
                    : null}
                </div>
              ) : null}
            </div>
          )}
        </Card>
      </div>
    </div>
  )
}
