type PathStep = {
  transaction_id?: string | number
  timestamp?: string | number
  source_account?: string | number
  destination_account?: string | number
  amount?: string | number
}

function clock(timestamp: string | number | undefined): string {
  const text = String(timestamp ?? "")
  return text.length >= 16 ? text.slice(11, 16) : text
}

export function MoneyPath({ steps }: { steps: PathStep[] }) {
  if (!steps.length) return <p className="text-sm text-[var(--muted)]">No money path is stored for this selection.</p>
  const accounts: string[] = []
  for (const step of steps) {
    const source = String(step.source_account ?? "")
    const destination = String(step.destination_account ?? "")
    if (source && !accounts.includes(source)) accounts.push(source)
    if (destination && !accounts.includes(destination)) accounts.push(destination)
  }
  const width = Math.max(420, accounts.length * 128)
  const height = 168
  const positions = Object.fromEntries(accounts.map((account, index) => [account, 56 + index * 128]))

  return (
    <div className="max-w-full space-y-3">
      <div className="max-w-full overflow-x-auto rounded-lg border border-[var(--line)] bg-[var(--bg-elev)] p-2">
        <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Directed money path">
          <defs>
            <marker id="money-arrow" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
              <path d="M0,0 L6,3 L0,6" fill="#3ec6d8" />
            </marker>
          </defs>
          {steps.map((step, index) => {
            const source = String(step.source_account ?? "")
            const destination = String(step.destination_account ?? "")
            const x1 = positions[source] ?? 56
            const x2 = positions[destination] ?? 184
            const lane = 28 + (index % 4) * 14
            return (
              <g key={String(step.transaction_id ?? index)}>
                <line x1={x1} y1={lane} x2={x2} y2={lane} stroke="#3ec6d8" strokeWidth="2" markerEnd="url(#money-arrow)" />
              </g>
            )
          })}
          {accounts.map((account) => (
            <g key={account}>
              <circle cx={positions[account]} cy="108" r="18" fill="#163252" stroke="#4d8dff" strokeWidth="2" />
              <text x={positions[account]} y="146" textAnchor="middle" fill="#e7eef8" fontSize="12">{account}</text>
            </g>
          ))}
        </svg>
      </div>
      <ol className="max-w-full space-y-1 break-words text-sm">
        {steps.map((step, index) => (
          <li key={String(step.transaction_id ?? index)}>
            {String(step.source_account ?? "")} → {String(step.destination_account ?? "")} · {String(step.amount ?? "")} · {clock(step.timestamp)}
            {step.transaction_id ? ` · ${String(step.transaction_id)}` : ""}
          </li>
        ))}
      </ol>
    </div>
  )
}
