export function formatLocal(iso: string | null | undefined): string {
  if (!iso) return "—"
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return date.toLocaleString()
}

export function formatMetric(value: number | null | undefined, digits = 3): string {
  if (value == null || Number.isNaN(value)) return "undefined"
  return value.toFixed(digits)
}

export function riskClass(score: number): string {
  if (score >= 0.8) return "risk-high"
  if (score >= 0.5) return "risk-mid"
  return "risk-low"
}
