import { useEffect, useState } from "react"
import { NavLink, Outlet } from "react-router-dom"
import {
  Activity,
  Bell,
  Bot,
  Briefcase,
  Database,
  GitBranch,
  LayoutDashboard,
  Menu,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  ScanSearch,
  ScrollText,
  Settings,
  Sun,
  ArrowLeftRight,
} from "lucide-react"
import { api } from "../lib/api"
import { AssistantPanel } from "./AssistantPanel"

const links = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/data", label: "Data Management", icon: Database },
  { to: "/detection", label: "Fraud Detection", icon: ScanSearch },
  { to: "/monitor", label: "Transaction Monitor", icon: ArrowLeftRight },
  { to: "/explorer", label: "Fraud Ring Explorer", icon: GitBranch },
  { to: "/cases", label: "Investigation Cases", icon: Briefcase },
  { to: "/alerts", label: "Alerts", icon: Bell },
  { to: "/assistant", label: "AI Assistant", icon: Bot },
  { to: "/evaluation", label: "Model Evaluation", icon: Activity },
  { to: "/audit", label: "Audit Logs", icon: ScrollText },
  { to: "/settings", label: "Settings", icon: Settings },
]

export function Layout() {
  const [collapsed, setCollapsed] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const [theme, setTheme] = useState(() => localStorage.getItem("nt-theme") === "light" ? "light" : "dark")
  const [chatOpen, setChatOpen] = useState(false)
  const [userLabel, setUserLabel] = useState("Local investigator")

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem("nt-theme", theme)
  }, [theme])

  useEffect(() => {
    api.authStatus().then((status) => {
      if (status.user?.username) setUserLabel(`${status.user.username} · ${status.user.role}`)
      else if (status.auth_required) setUserLabel("Sign-in required")
    }).catch(() => undefined)
  }, [])

  return (
    <div className={`min-h-screen ${collapsed ? "lg:grid lg:grid-cols-[76px_1fr]" : "lg:grid lg:grid-cols-[250px_1fr]"}`}>
      <aside className={`border-b border-[var(--line)] bg-[var(--bg-elev)] px-3 py-4 lg:border-b-0 lg:border-r ${mobileOpen ? "block" : "hidden lg:block"}`}>
        <div className="mb-5 flex items-center justify-between gap-2">
          <div className="flex items-center gap-3">
            <svg width="34" height="34" viewBox="0 0 64 64" aria-hidden="true">
              <rect width="64" height="64" rx="14" fill="#10233a" />
              <circle cx="20" cy="22" r="6" fill="#3ec6d8" />
              <circle cx="44" cy="18" r="5" fill="#4d8dff" />
              <circle cx="34" cy="44" r="7" fill="#e06a6a" />
              <path d="M25 25 L39 20 M24 27 L31 38 M41 23 L36 38" stroke="var(--muted)" strokeWidth="2" />
            </svg>
            {!collapsed && (
              <div>
                <div className="text-base font-semibold tracking-wide">NeuroTrace</div>
                <div className="text-xs text-[var(--muted)]">Fraud investigation</div>
              </div>
            )}
          </div>
          <button className="hidden rounded-lg p-1 text-[var(--muted)] hover:bg-[var(--bg-hover)] lg:inline-flex" onClick={() => setCollapsed((value) => !value)} aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}>
            {collapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
          </button>
        </div>
        <nav className="flex flex-col gap-1">
          {links.map((link) => {
            const Icon = link.icon
            return (
              <NavLink
                key={link.to}
                to={link.to}
                end={link.to === "/"}
                title={link.label}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-2 rounded-lg px-3 py-2 text-sm transition ${
                    isActive ? "bg-[var(--bg-hover)] text-[var(--text)]" : "text-[var(--muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text)]"
                  }`
                }
              >
                <Icon size={16} />
                {!collapsed && link.label}
              </NavLink>
            )
          })}
        </nav>
        <div className="mt-6 rounded-xl border border-[var(--line)] px-3 py-3 text-xs text-[var(--muted)]">
          {!collapsed && <div className="mb-1 text-[var(--text)]">{userLabel}</div>}
          <button className="inline-flex items-center gap-2" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>
            {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
            {!collapsed && (theme === "dark" ? "Light mode" : "Dark mode")}
          </button>
        </div>
      </aside>
      <div className="min-w-0">
        <div className="flex items-center justify-between border-b border-[var(--line)] px-4 py-3 lg:hidden">
          <button className="inline-flex items-center gap-2 text-sm" onClick={() => setMobileOpen((value) => !value)} aria-label="Open navigation">
            <Menu size={18} /> Menu
          </button>
          <span className="text-sm font-medium">NeuroTrace</span>
        </div>
        <main className="nt-enter px-4 py-6 md:px-8">
          <Outlet />
        </main>
      </div>
      <AssistantPanel open={chatOpen} onOpen={() => setChatOpen(true)} onClose={() => setChatOpen(false)} />
    </div>
  )
}
