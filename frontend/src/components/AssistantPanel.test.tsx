import { render, screen } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { describe, expect, it, vi } from "vitest"
import { AssistantPanel } from "./AssistantPanel"
import { Markdown } from "./Markdown"

describe("assistant markdown", () => {
  it("renders emphasis, lists, and code blocks", () => {
    render(<Markdown text={"### Retrieved Facts\n**Lead**\n- ACC-H01\n* **Baseline\nmetrics:** 1.0\n*(note)*\n```\nscore 0.91\n```"} />)
    expect(screen.getByText("Retrieved Facts")).toBeInTheDocument()
    expect(screen.getByText("Lead")).toBeInTheDocument()
    expect(screen.getByText("Baseline metrics:")).toBeInTheDocument()
    expect(screen.getByText("(note)")).toBeInTheDocument()
    expect(screen.getByText("ACC-H01")).toBeInTheDocument()
    expect(screen.getByText("score 0.91")).toBeInTheDocument()
  })
})

describe("assistant panel", () => {
  it("shows knowledge mode and sends a question to the backend", async () => {
    const items: { id: string; role: string; content: string; created_at: string }[] = []
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url.endsWith("/api/assistant/status")) {
        return { ok: true, text: async () => JSON.stringify({ available: true, provider: null, model: null, mode: "knowledge", llm_configured: false, detail: "Knowledge Mode. Answers use stored NeuroTrace results and built-in notes." }) }
      }
      if (url.endsWith("/api/assistant/history") && (!init || init.method !== "DELETE")) {
        return { ok: true, text: async () => JSON.stringify({ suggestions: ["What does NeuroTrace do?"], llm_configured: false, mode: "knowledge", items }) }
      }
      if (url.endsWith("/api/assistant/chat")) {
        items.push({ id: "u1", role: "user", content: "What does NeuroTrace do?", created_at: "2026-12-22T22:00:00Z" })
        items.push({ id: "a1", role: "assistant", content: "NeuroTrace scores accounts from payment graphs.", created_at: "2026-12-22T22:00:00Z" })
        return { ok: true, text: async () => JSON.stringify({ answer: "NeuroTrace scores accounts from payment graphs.", source: "knowledge", mode: "knowledge", facts: [], warning: null, created_at: "2026-12-22T22:00:00Z" }) }
      }
      return { ok: true, text: async () => JSON.stringify({}) }
    })
    vi.stubGlobal("fetch", fetchMock)
    render(<AssistantPanel open onOpen={() => undefined} onClose={() => undefined} fullPage />)
    expect(await screen.findByText("Knowledge Mode")).toBeInTheDocument()
    await userEvent.type(screen.getByPlaceholderText("Ask about an account, ring, or run"), "What does NeuroTrace do?")
    await userEvent.click(screen.getByRole("button", { name: "Send" }))
    expect(await screen.findByText("NeuroTrace scores accounts from payment graphs.")).toBeInTheDocument()
    expect(fetchMock.mock.calls.some((call) => String(call[0]).endsWith("/api/assistant/chat"))).toBe(true)
  })
})
