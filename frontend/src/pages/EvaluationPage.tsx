import { useEffect, useMemo, useState } from "react"
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts"
import { api, type Run, type SweepPoint } from "../lib/api"
import { formatMetric } from "../lib/format"
import { Banner, Button, Card, PageHeader, Select } from "../components/ui"

type MetricsBlock = {
  precision: number | null
  recall: number | null
  f1: number | null
  pr_auc: number | null
  roc_auc?: number | null
  curves?: { precision_recall: { recall: number; precision: number }[]; roc: { fpr: number; tpr: number }[] }
  false_positives: number
  confusion_matrix: { tn: number; fp: number; fn: number; tp: number }
  precision_at_k: { k: number; precision_at_k: number | null }
  precision_at_10: { precision_at_k: number | null }
  hard_negatives: { hard_negative_count: number; false_positives: number; false_positive_rate: number | null; reason?: string }
  support: number
}

export function EvaluationPage() {
  const [runs, setRuns] = useState<Run[]>([])
  const [runId, setRunId] = useState("")
  const [threshold, setThreshold] = useState(0.5)
  const [payload, setPayload] = useState<Record<string, unknown> | null>(null)
  const [sweep, setSweep] = useState<{ graphsage: SweepPoint[]; baseline: SweepPoint[] } | null>(null)
  const [error, setError] = useState("")
  const [ringReport, setRingReport] = useState<Record<string, unknown> | null>(null)
  const [ringBusy, setRingBusy] = useState(false)
  const [ringError, setRingError] = useState("")

  useEffect(() => {
    api.runs().then((rows) => {
      const ok = rows.filter((row) => row.status === "succeeded")
      setRuns(ok)
      if (ok[0]) {
        setRunId(ok[0].id)
        setThreshold(ok[0].threshold)
      }
    }).catch((err: Error) => setError(err.message))
  }, [])

  useEffect(() => {
    if (!runId) return
    const selected = runs.find((run) => run.id === runId)
    if (selected) setThreshold(Number(selected.threshold.toFixed(2)))
    api.metrics(runId).then(setPayload).catch((err: Error) => setError(err.message))
    api.sweep(runId, "validation").then(setSweep).catch((err: Error) => setError(err.message))
  }, [runId, runs])

  const [live, setLive] = useState<Record<string, unknown> | null>(null)
  useEffect(() => {
    if (!runId) return
    api.metrics(runId, threshold).then(setLive).catch((err: Error) => setError(err.message))
  }, [runId, threshold])

  const chart = useMemo(() => {
    if (!sweep) return []
    return sweep.graphsage.map((point, index) => ({
      threshold: point.threshold,
      gnnPrecision: point.precision,
      gnnRecall: point.recall,
      basePrecision: sweep.baseline[index]?.precision,
      baseRecall: sweep.baseline[index]?.recall,
    }))
  }, [sweep])

  const selectedRun = runs.find((run) => run.id === runId)
  const scoringOnly = Boolean(payload && (payload.scoring_only || payload.comparison == null))

  async function runRingHoldout() {
    if (!selectedRun) return
    setRingBusy(true)
    setRingError("")
    setRingReport(null)
    try {
      setRingReport(await api.ringHoldout(selectedRun.dataset_id, selectedRun.seed))
    } catch (err) {
      setRingError(err instanceof Error ? err.message : "Ring holdout failed")
    } finally {
      setRingBusy(false)
    }
  }
  const comparison = payload?.comparison as { graphsage: { test: MetricsBlock; validation_threshold: number }; baseline: { test: MetricsBlock; validation_threshold: number } } | undefined
  const liveGnn = live?.graphsage as MetricsBlock | undefined
  const liveBase = live?.baseline as MetricsBlock | undefined

  return (
    <div>
      <PageHeader title="Model evaluation" subtitle="GraphSAGE and the Random Forest baseline are scored on the same held-out accounts. Move the threshold to see precision and recall change. These figures are not real-world banking accuracy." />
      {error && <Banner tone="error">{error}</Banner>}
      {!runs.length && <Banner>Complete a detection run to view live metrics.</Banner>}
      {runId && scoringOnly && payload && <Banner>This run scored accounts with a saved model. Precision and recall are not reported.</Banner>}
      <div className="mb-4 grid gap-3 md:grid-cols-2">
        <Select value={runId} onChange={(e) => setRunId(e.target.value)}>
          {runs.map((run) => <option key={run.id} value={run.id}>{run.id} · {run.model_name}</option>)}
        </Select>
        <label className="text-sm text-[var(--muted)]">Inspection threshold {threshold.toFixed(2)}
          <input className="mt-2 w-full" type="range" min={0.05} max={0.95} step={0.05} value={threshold} onChange={(e) => setThreshold(Number(e.target.value))} />
        </label>
      </div>
      {comparison && (
        <div className="mb-4 grid gap-4 lg:grid-cols-2">
          <MetricCard title="GraphSAGE held-out test metrics" block={comparison.graphsage.test} threshold={comparison.graphsage.validation_threshold} />
          <MetricCard title="Baseline held-out test metrics" block={comparison.baseline.test} threshold={comparison.baseline.validation_threshold} />
        </div>
      )}
      {comparison && (
        <p className="mb-3 text-sm text-[var(--muted)]">
          The cards above use the validation-selected thresholds. The cards below recompute the same held-out test accounts at the inspection threshold.
        </p>
      )}
      {!scoringOnly && liveGnn && liveBase && (
        <div className="grid gap-4 lg:grid-cols-2">
          <MetricCard title="GraphSAGE at inspection threshold" block={liveGnn} threshold={threshold} />
          <MetricCard title="Baseline at inspection threshold" block={liveBase} threshold={threshold} />
        </div>
      )}
      {selectedRun && (
        <Card className="mt-4">
          <h2 className="mb-2 text-sm font-medium">Ring holdout</h2>
          <p className="mb-3 text-sm text-[var(--muted)]">
            This retrains both models with one whole fraud ring kept out of training and validation. Ring ids choose the split and are not features. Thresholds are selected on the remaining validation accounts.
          </p>
          <Button disabled={ringBusy} onClick={() => void runRingHoldout()}>{ringBusy ? "Evaluating held-out ring…" : "Evaluate a held-out ring"}</Button>
          {ringError && <div className="mt-3"><Banner tone="error">{ringError}</Banner></div>}
          {ringReport && (
            <div className="mt-3 grid gap-3 md:grid-cols-2 text-sm">
              <div>
                <div className="text-[var(--muted)]">Held-out generator ring</div>
                <div>{String(ringReport.held_out_ring)}</div>
              </div>
              <div>
                <div className="text-[var(--muted)]">GraphSAGE precision / recall / PR-AUC</div>
                <div>{formatMetric((ringReport.graphsage as { precision: number | null }).precision)} / {formatMetric((ringReport.graphsage as { recall: number | null }).recall)} / {formatMetric((ringReport.graphsage as { pr_auc: number | null }).pr_auc)}</div>
              </div>
              <div>
                <div className="text-[var(--muted)]">Baseline precision / recall / PR-AUC</div>
                <div>{formatMetric((ringReport.baseline as { precision: number | null }).precision)} / {formatMetric((ringReport.baseline as { recall: number | null }).recall)} / {formatMetric((ringReport.baseline as { pr_auc: number | null }).pr_auc)}</div>
              </div>
              <p className="md:col-span-2 text-xs text-[var(--muted)]">{String(ringReport.note ?? "")}</p>
            </div>
          )}
        </Card>
      )}
      {comparison?.graphsage.test.curves && (
        <div className="mt-4 grid gap-4 lg:grid-cols-2">
          <Card>
            <h2 className="mb-3 text-sm font-medium">GraphSAGE held-out precision-recall curve</h2>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={comparison.graphsage.test.curves.precision_recall}>
                  <XAxis dataKey="recall" stroke="var(--muted)" domain={[0, 1]} />
                  <YAxis stroke="var(--muted)" domain={[0, 1]} />
                  <Tooltip />
                  <Line type="monotone" dataKey="precision" stroke="#3ec6d8" dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-2 text-xs text-[var(--muted)]">Curve points come from the held-out test split at the validation-selected threshold context. They are not a new training result.</p>
          </Card>
          <Card>
            <h2 className="mb-3 text-sm font-medium">GraphSAGE held-out ROC curve</h2>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={comparison.graphsage.test.curves.roc}>
                  <XAxis dataKey="fpr" stroke="var(--muted)" domain={[0, 1]} />
                  <YAxis dataKey="tpr" stroke="var(--muted)" domain={[0, 1]} />
                  <Tooltip />
                  <Line type="monotone" dataKey="tpr" stroke="#4d8dff" dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </Card>
        </div>
      )}
      {!scoringOnly && <Card className="mt-4">
        <h2 className="mb-3 text-sm font-medium">Validation threshold curve</h2>
        <div className="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chart}>
              <CartesianGrid stroke="var(--line)" />
              <XAxis dataKey="threshold" stroke="var(--muted)" />
              <YAxis stroke="var(--muted)" domain={[0, 1]} />
              <Tooltip />
              <Legend />
              <Line type="monotone" dataKey="gnnPrecision" name="GNN precision" stroke="#3ec6d8" dot={false} />
              <Line type="monotone" dataKey="gnnRecall" name="GNN recall" stroke="#4d8dff" dot={false} />
              <Line type="monotone" dataKey="basePrecision" name="Baseline precision" stroke="#e0a15a" dot={false} />
              <Line type="monotone" dataKey="baseRecall" name="Baseline recall" stroke="#e06a6a" dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>
        <p className="mt-2 text-xs text-[var(--muted)]">The operating threshold is chosen on validation data. The slider recomputes held-out test metrics for inspection only. If a model’s scores sit near 0 or 1, several thresholds can produce the same test metrics.</p>
      </Card>}
    </div>
  )
}

function MetricCard({ title, block, threshold }: { title: string; block: MetricsBlock; threshold: number }) {
  const cm = block.confusion_matrix
  return (
    <Card>
      <h2 className="mb-3 text-sm font-medium">{title}</h2>
      <dl className="grid grid-cols-2 gap-2 text-sm">
        <div>Threshold<div>{threshold.toFixed(2)}</div></div>
        <div>Support<div>{block.support}</div></div>
        <div>Precision<div>{formatMetric(block.precision)}</div></div>
        <div>Recall<div>{formatMetric(block.recall)}</div></div>
        <div>F1<div>{formatMetric(block.f1)}</div></div>
        <div>PR-AUC<div>{formatMetric(block.pr_auc)}</div></div>
        <div>ROC-AUC<div>{formatMetric(block.roc_auc)}</div></div>
        <div>Precision@K<div>{formatMetric(block.precision_at_k?.precision_at_k)}</div></div>
        <div>Precision@10<div>{formatMetric(block.precision_at_10?.precision_at_k)}</div></div>
        <div>False positives<div>{block.false_positives}</div></div>
        <div>Hard-negative FPR<div>{formatMetric(block.hard_negatives?.false_positive_rate)}</div></div>
      </dl>
      <div className="mt-3 grid grid-cols-2 gap-2 text-center text-xs">
        <div className="rounded bg-[var(--bg-input)] p-2">TN {cm?.tn}</div>
        <div className="rounded bg-[var(--bg-input)] p-2">FP {cm?.fp}</div>
        <div className="rounded bg-[var(--bg-input)] p-2">FN {cm?.fn}</div>
        <div className="rounded bg-[var(--bg-input)] p-2">TP {cm?.tp}</div>
      </div>
      <p className="mt-2 text-xs text-[var(--muted)]">Hard negatives in split: {block.hard_negatives?.hard_negative_count ?? 0}. False positives among them: {block.hard_negatives?.false_positives ?? 0}.</p>
    </Card>
  )
}
