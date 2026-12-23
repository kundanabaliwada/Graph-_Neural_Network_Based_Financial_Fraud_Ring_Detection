import { useEffect, useState } from "react"
import { api } from "../lib/api"
import { Banner, Button, Card, Input, PageHeader } from "../components/ui"

export function SettingsPage() {
  const [about, setAbout] = useState<Record<string, unknown> | null>(null)
  const [policy, setPolicy] = useState<{ hold_threshold: number; note: string; hold_rule: string; block_rule: string; allow_rule: string } | null>(null)
  const [hold, setHold] = useState("0.40")
  const [authRequired, setAuthRequired] = useState(false)
  const [username, setUsername] = useState("")
  const [password, setPassword] = useState("")
  const [message, setMessage] = useState("")
  const [error, setError] = useState("")

  useEffect(() => {
    Promise.all([api.about(), api.policy(), api.authStatus()]).then(([aboutPayload, policyPayload, auth]) => {
      setAbout(aboutPayload)
      setPolicy(policyPayload)
      setHold(String(policyPayload.hold_threshold))
      setAuthRequired(auth.auth_required)
    }).catch((err: Error) => setError(err.message))
  }, [])

  async function save() {
    setError("")
    setMessage("")
    try {
      const saved = await api.savePolicy(Number(hold))
      setHold(String(saved.hold_threshold))
      setMessage("Hold threshold saved. New reviews use this value. BLOCK still uses each run's operating threshold.")
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save the policy")
    }
  }

  async function signIn() {
    setError("")
    try {
      const session = await api.login(username, password)
      localStorage.setItem("nt-token", session.token)
      setMessage(`Signed in as ${session.username}.`)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Sign-in failed")
    }
  }

  return (
    <div>
      <PageHeader title="Settings" subtitle="Review policy, sign-in, model configuration, and responsible-use limits." />
      {error && <Banner tone="error">{error}</Banner>}
      {message && <Banner>{message}</Banner>}
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <h2 className="mb-2 text-sm font-medium">Decision policy</h2>
          <p className="mb-3 text-sm text-[var(--muted)]">{policy?.allow_rule} {policy?.hold_rule} {policy?.block_rule}</p>
          <label className="text-sm">Hold threshold
            <Input className="mt-1" value={hold} onChange={(event) => setHold(event.target.value)} />
          </label>
          <Button className="mt-3" onClick={() => void save()}>Save hold threshold</Button>
          <p className="mt-2 text-xs text-[var(--muted)]">{policy?.note}</p>
        </Card>
        <Card>
          <h2 className="mb-2 text-sm font-medium">Local sign-in</h2>
          <p className="mb-3 text-sm text-[var(--muted)]">
            {authRequired ? "This deployment requires a username and password." : "Local sign-in is off. The investigation workspace is available without a password."}
          </p>
          <Input className="mb-2" placeholder="Username" value={username} onChange={(event) => setUsername(event.target.value)} />
          <Input type="password" placeholder="Password" value={password} onChange={(event) => setPassword(event.target.value)} />
          <Button className="mt-3" variant="ghost" onClick={() => void signIn()}>Sign in</Button>
        </Card>
        <Card>
          <h2 className="mb-2 text-sm font-medium">Model configuration</h2>
          <pre className="overflow-auto text-xs text-[var(--text-soft)]">{JSON.stringify(about?.model ?? { status: "API unavailable" }, null, 2)}</pre>
        </Card>
        <Card>
          <h2 className="mb-2 text-sm font-medium">Responsible use</h2>
          <p className="text-sm leading-6 text-[var(--text-soft)]">{String(about?.responsible_use ?? "NeuroTrace is a prototype decision-support tool.")}</p>
        </Card>
      </div>
    </div>
  )
}
