import { useEffect, useRef, useState } from "react"
import { Bot, Copy, Maximize2, Minimize2, X } from "lucide-react"
import { api } from "../lib/api"
import { formatLocal } from "../lib/format"
import { Button } from "./ui"
import { Markdown } from "./Markdown"

type Message = { id?: string; role: string; content: string; created_at?: string }
type Status = { mode: "llm" | "knowledge" | "unavailable"; detail: string }

const STATUS_LABEL = {
  llm: "AI Connected",
  knowledge: "Knowledge Mode",
  unavailable: "Service Unavailable",
} as const

export function AssistantPanel({ open, onOpen, onClose, fullPage = false }: { open: boolean; onOpen: () => void; onClose: () => void; fullPage?: boolean }) {
  const [messages, setMessages] = useState<Message[]>([])
  const [suggestions, setSuggestions] = useState<string[]>([])
  const [status, setStatus] = useState<Status | null>(null)
  const [draft, setDraft] = useState("")
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState("")
  const [lastFailed, setLastFailed] = useState("")
  const [expanded, setExpanded] = useState(false)
  const endRef = useRef<HTMLDivElement>(null)

  async function refresh() {
    const [history, nextStatus] = await Promise.all([api.assistantHistory(), api.assistantStatus()])
    setMessages(history.items)
    setSuggestions(history.suggestions)
    setStatus(nextStatus)
  }

  useEffect(() => {
    if (!open && !fullPage) return
    refresh().catch(() => {
      setStatus({ mode: "unavailable", detail: "The assistant service could not be reached." })
      setError("The assistant service could not be reached.")
    })
  }, [open, fullPage])

  useEffect(() => {
    endRef.current?.scrollIntoView?.({ behavior: "smooth" })
  }, [messages, busy])

  async function send(text: string) {
    const message = text.trim()
    if (!message || busy) return
    setBusy(true)
    setError("")
    setLastFailed("")
    setDraft("")
    setMessages((current) => [...current, { role: "user", content: message, created_at: new Date().toISOString() }])
    try {
      const reply = await api.assistantChat(message)
      if (reply.warning) setError(reply.warning)
      await refresh()
    } catch (err) {
      setLastFailed(message)
      setError(err instanceof Error ? err.message : "Assistant request failed")
    } finally {
      setBusy(false)
    }
  }

  const mode = status?.mode ?? "unavailable"
  const panel = (
    <section className={`flex flex-col border border-[var(--line)] bg-[var(--bg-elev)] shadow-xl ${fullPage ? "min-h-[70vh] rounded-2xl" : expanded ? "fixed inset-4 z-40 rounded-2xl" : "fixed bottom-20 right-4 z-40 h-[min(640px,calc(100vh-7rem))] w-[min(420px,calc(100vw-2rem))] rounded-2xl"}`}>
      <header className="flex items-center justify-between gap-3 border-b border-[var(--line)] px-4 py-3">
        <div className="min-w-0">
          <div className="text-sm font-medium">NeuroTrace AI</div>
          <div className="text-xs text-[var(--muted)]">Fraud Investigation Assistant</div>
        </div>
        <div className="flex items-center gap-2">
          <span className={`rounded-full border px-2 py-1 text-[11px] ${mode === "llm" ? "border-[var(--cyan)] text-[var(--cyan)]" : mode === "knowledge" ? "border-[var(--line)] text-[var(--muted)]" : "border-[var(--amber)] text-[var(--amber)]"}`}>
            {status ? STATUS_LABEL[mode] : "Checking status"}
          </span>
          {!fullPage && (
            <button aria-label={expanded ? "Minimize assistant" : "Maximize assistant"} onClick={() => setExpanded((value) => !value)}>
              {expanded ? <Minimize2 size={16} /> : <Maximize2 size={16} />}
            </button>
          )}
          {!fullPage && <button aria-label="Close assistant" onClick={onClose}><X size={16} /></button>}
        </div>
      </header>
      {status && (
        <p className="border-b border-[var(--line)] px-4 py-2 text-xs text-[var(--muted)]">{status.detail}</p>
      )}
      <div className="flex-1 space-y-3 overflow-auto px-4 py-3">
        {!messages.length && <p className="text-sm text-[var(--muted)]">Ask about a stored account, ring, alert, or the latest detection run.</p>}
        {messages.map((message, index) => (
          <div key={message.id ?? index} className={`max-w-[90%] rounded-2xl px-3 py-2 text-sm ${message.role === "user" ? "ml-auto bg-[#1d6f8a] text-white" : "bg-[var(--bg-card)] text-[var(--text)]"}`}>
            <div className="mb-1 text-[11px] opacity-70">{message.role === "user" ? "You" : "NeuroTrace AI"} · {formatLocal(message.created_at)}</div>
            {message.role === "assistant" ? <Markdown text={message.content} /> : <p className="whitespace-pre-wrap">{message.content}</p>}
            {message.role === "assistant" && (
              <button className="mt-2 flex items-center gap-1 text-xs text-[var(--muted)]" onClick={() => void navigator.clipboard.writeText(message.content)}>
                <Copy size={12} /> Copy
              </button>
            )}
          </div>
        ))}
        {busy && (
          <div className="flex items-center gap-1" aria-label="Assistant is typing">
            <span className="nt-dot" />
            <span className="nt-dot" />
            <span className="nt-dot" />
          </div>
        )}
        <div ref={endRef} />
      </div>
      <div className="border-t border-[var(--line)] px-3 py-3">
        {error && (
          <div className="mb-2 flex flex-wrap items-center gap-2 text-xs text-[var(--red)]">
            <p>{error}</p>
            {lastFailed && <button className="underline" onClick={() => void send(lastFailed)}>Retry</button>}
          </div>
        )}
        <div className="mb-2 flex flex-wrap gap-2">
          {suggestions.map((item) => (
            <button key={item} className="rounded-full border border-[var(--line)] px-2 py-1 text-xs text-[var(--muted)]" onClick={() => void send(item)}>{item}</button>
          ))}
        </div>
        <form className="flex flex-col gap-2 sm:flex-row" onSubmit={(event) => { event.preventDefault(); void send(draft) }}>
          <input className="flex-1 rounded-lg border border-[var(--line)] bg-[var(--bg-input)] px-3 py-2 text-sm" value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="Ask about an account, ring, or run" />
          <Button disabled={busy || !draft.trim()}>Send</Button>
        </form>
        <button className="mt-2 text-xs text-[var(--muted)]" onClick={() => void api.clearAssistant().then(refresh).catch((err: Error) => setError(err.message))}>Clear conversation</button>
      </div>
    </section>
  )

  if (fullPage) return panel
  return (
    <>
      {open && panel}
      <button className="fixed bottom-4 right-4 z-40 flex h-12 w-12 items-center justify-center rounded-full bg-[#1d6f8a] text-white shadow-lg" aria-label="Open NeuroTrace AI" onClick={open ? onClose : onOpen}>
        <Bot size={20} />
      </button>
    </>
  )
}
