import { render, screen } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import App from "./App"

vi.stubGlobal("fetch", vi.fn(async () => ({
  ok: true,
  text: async () => JSON.stringify({
    accounts: 0,
    transactions: 0,
    flagged_accounts: 0,
    suspicious_rings: 0,
    high_risk_alerts: 0,
    model_status: "idle",
    risk_distribution: { low: 0, medium: 0, high: 0 },
    recent_alerts: [],
    performance: null,
    disclaimer: "Synthetic metrics are not real-world banking accuracy.",
  }),
})))

describe("NeuroTrace shell", () => {
  it("renders the product name and demo action", async () => {
    render(<App />)
    expect(screen.getAllByText("NeuroTrace").length).toBeGreaterThan(0)
    expect(screen.getByRole("link", { name: "AI Assistant" })).toBeInTheDocument()
    expect(await screen.findByText("Load demo and run GraphSAGE")).toBeInTheDocument()
  })
})
