const API_BASE = import.meta.env.VITE_API_BASE_URL ?? ""

export class ApiError extends Error {
  status: number
  errors: string[]
  constructor(status: number, message: string, errors: string[] = []) {
    super(message)
    this.status = status
    this.errors = errors
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers)
  const token = localStorage.getItem("nt-token")
  if (token && !headers.has("Authorization")) headers.set("Authorization", `Bearer ${token}`)
  const response = await fetch(`${API_BASE}${path}`, { ...init, headers })
  const text = await response.text()
  const data = text ? JSON.parse(text) : null
  if (!response.ok) {
    const detail = data?.detail
    if (detail && typeof detail === "object") {
      throw new ApiError(response.status, detail.message ?? "Request failed", detail.errors ?? [])
    }
    throw new ApiError(response.status, typeof detail === "string" ? detail : "Request failed")
  }
  return data as T
}

export type Dataset = {
  id: string
  name: string
  source: string
  row_count: number
  account_count: number
  label_status: string
  created_at: string
  validation: {
    warnings?: string[]
    defaults_applied?: string[]
    label_status?: string
    ground_truth?: Record<string, unknown>
  }
}

export type Run = {
  id: string
  dataset_id: string
  model_name: string
  model_version: string
  threshold: number
  seed: number
  status: string
  metrics: Record<string, unknown>
  error: string | null
  created_at: string
  finished_at: string | null
}

export type AlertItem = {
  id: string
  run_id: string
  account_id: string
  ring_id: string | null
  risk_score: number
  threshold: number
  model_name: string
  status: string
  decision: string
  message: string
  fraud_detected: boolean
  notes: string
  previous_alert_id: string | null
  previously_reviewed: boolean
  previous_status: string | null
  history_hint: { alert_id: string; status: string; notes: string; run_id: string; created_at: string } | null
  created_at: string
  evidence: {
    reason_summaries: string[]
    feature_contributions?: { feature: string; value: number; reference_median: number; delta: number }[]
    explanation_note?: string
    related_accounts: string[]
    shared_devices: { device_id: string; accounts: string[] }[]
    suspicious_paths: Record<string, string | number>[]
    influential_connections: { account_id: string; risk_score: number; relations: string[] }[]
    ring_accounts: string[]
    disclaimer: string
    model_output_note: string
  }
  audit?: { id: string; action: string; actor: string; notes: string; created_at: string }[]
}

export const api = {
  overview: () => request<Record<string, unknown>>("/api/overview"),
  about: () => request<Record<string, unknown>>("/api/about"),
  datasets: () => request<Dataset[]>("/api/datasets"),
  loadDemo: (seed = 42, preset = "standard") =>
    request<Dataset>("/api/datasets/demo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed, name: "NeuroTrace demo scenario", preset }),
    }),
  upload: (file: File) => {
    const body = new FormData()
    body.append("file", file)
    return request<Dataset>("/api/datasets/upload", { method: "POST", body })
  },
  preview: (id: string) => request<{ columns: string[]; rows: Record<string, unknown>[]; row_count: number; summary: string; blocked: number; allowed: number }>(`/api/datasets/${id}/preview`),
  runs: () => request<Run[]>("/api/runs"),
  detect: (dataset_id: string, model_name: string, threshold: number | null, seed: number, source_run_id?: string) =>
    request<Run>("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_id, model_name, threshold, seed, source_run_id: source_run_id || null }),
    }),
  ringHoldout: (datasetId: string, seed: number) =>
    request<Record<string, unknown>>(`/api/datasets/${datasetId}/ring-holdout`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ seed }),
    }),
  metrics: (runId: string, threshold?: number) =>
    request<Record<string, unknown>>(`/api/runs/${runId}/metrics${threshold != null ? `?threshold=${threshold}` : ""}`),
  sweep: (runId: string, split: string) =>
    request<{ graphsage: SweepPoint[]; baseline: SweepPoint[]; note: string }>(`/api/runs/${runId}/threshold-sweep?split=${split}`),
  graph: (runId: string, params: URLSearchParams) =>
    request<GraphPayload>(`/api/runs/${runId}/graph?${params.toString()}`),
  decisions: (runId: string, decision?: string, pageSize = 8) =>
    request<DecisionPage>(`/api/runs/${runId}/decisions?page_size=${pageSize}${decision ? `&decision=${decision}` : ""}`),
  account: (runId: string, accountId: string) =>
    request<Record<string, unknown>>(`/api/runs/${runId}/accounts/${encodeURIComponent(accountId)}`),
  alerts: (query: string) => request<{ total: number; items: AlertItem[] }>(`/api/alerts?${query}`),
  cases: (runId: string) => request<{ run_id: string; items: { ring_id: string; run_id: string; size: number; open_alerts: number; reviewed_alerts: number }[] }>(`/api/runs/${runId}/cases`),
  caseDetail: (runId: string, ringId: string) => request<any>(`/api/runs/${runId}/cases/${ringId}`),
  decideCase: (runId: string, ringId: string, decision: "confirmed" | "dismissed", notes: string, overrides: Record<string, string>) =>
    request<any>(`/api/runs/${runId}/cases/${ringId}/decision`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision, notes, overrides, actor: "investigator" }),
    }),
  latestRun: async () => {
    const runs = await request<Run[]>("/api/runs")
    return runs.find((run) => run.status === "succeeded") ?? null
  },
  alert: (id: string) => request<AlertItem>(`/api/alerts/${id}`),
  decide: (id: string, decision: "confirmed" | "dismissed", notes: string) =>
    request<AlertItem>(`/api/alerts/${id}/decision`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ decision, notes, actor: "investigator" }),
    }),
  note: (id: string, notes: string) =>
    request<AlertItem>(`/api/alerts/${id}/notes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ notes, actor: "investigator" }),
    }),
  audit: (page = 1) => request<{ total: number; items: { id: string; action: string; actor: string; notes: string; created_at: string; alert_id: string | null; run_id: string | null }[] }>(`/api/audit?page=${page}`),
  authStatus: () => request<{ auth_required: boolean; user: { username: string; role: string } | null; hold_threshold: number }>("/api/auth/status"),
  login: (username: string, password: string) =>
    request<{ token: string; username: string; role: string }>("/api/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    }),
  monitor: (runId: string, params: URLSearchParams) =>
    request<{ total: number; items: MonitorRow[]; note: string }>(`/api/runs/${runId}/transactions?${params.toString()}`),
  investigationCases: () => request<{ items: InvestigationCase[] }>("/api/cases"),
  updateCase: (caseId: string, payload: { status?: string; assignee?: string; notes?: string }) =>
    request<{ id: string; status: string; assignee: string; notes: string }>(`/api/cases/${caseId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  caseNote: (caseId: string, notes: string) =>
    request<{ id: string; notes: string }>(`/api/cases/${caseId}/notes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ notes }),
    }),
  assistantHistory: () => request<{ suggestions: string[]; llm_configured: boolean; mode: string; items: { id: string; role: string; content: string; created_at: string }[] }>("/api/assistant/history"),
  assistantStatus: () => request<{ available: boolean; provider: string | null; model: string | null; mode: "llm" | "knowledge" | "unavailable"; llm_configured: boolean; detail: string }>("/api/assistant/status"),
  assistantChat: (message: string) =>
    request<{ answer: string; source: string; mode: string; facts: string[]; warning: string | null; created_at: string }>("/api/assistant/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    }),
  clearAssistant: () => request<{ cleared: boolean }>("/api/assistant/history", { method: "DELETE" }),
  policy: () => request<{ hold_threshold: number; note: string; hold_rule: string; block_rule: string; allow_rule: string }>("/api/policy"),
  savePolicy: (hold_threshold: number) =>
    request<{ hold_threshold: number }>("/api/policy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ hold_threshold }),
    }),
}

export type MonitorRow = {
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

export type InvestigationCase = {
  id: string
  run_id: string
  ring_id: string
  status: string
  assignee: string
  notes: string
  risk_score: number | null
  classification: string | null
  accounts: string[]
  created_at: string
  updated_at: string
  evidence_summary: string | null
}

export type SweepPoint = {
  threshold: number
  precision: number | null
  recall: number | null
  f1: number | null
  false_positives: number
}

export type DecisionItem = {
  transaction_id: string
  source_account: string
  destination_account: string
  amount: number
  decision: string
  message: string
}

export type DecisionPage = {
  blocked: number
  held?: number
  allowed: number
  summary: string
  items: DecisionItem[]
  blocked_items: DecisionItem[]
  held_items?: DecisionItem[]
  allowed_items: DecisionItem[]
}

export type GraphPayload = {
  nodes: { id: string; type: string; label: string; risk_score?: number; flagged?: boolean; ring_id?: string | null; amount?: number; timestamp?: string; decision?: string; message?: string }[]
  edges: { id: string; source: string; target: string; type: string; amount?: number; timestamp?: string; transaction_id?: string; decision?: string; message?: string }[]
  rings_summary: { ring_id: string; accounts: string[]; size: number }[]
  truncated?: boolean
}
