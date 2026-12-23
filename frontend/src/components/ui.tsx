import type { ButtonHTMLAttributes, InputHTMLAttributes, ReactNode, SelectHTMLAttributes, TextareaHTMLAttributes } from "react"

export function PageHeader({ title, subtitle, action }: { title: string; subtitle: string; action?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-col gap-3 md:flex-row md:items-end md:justify-between">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        <p className="mt-1 max-w-3xl text-sm text-[var(--muted)]">{subtitle}</p>
      </div>
      {action}
    </div>
  )
}

export function Button({ children, variant = "primary", ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: "primary" | "ghost" | "danger" }) {
  const styles = {
    primary: "bg-[#1d6f8a] hover:bg-[#2383a3] text-white",
    ghost: "border border-[var(--line)] bg-transparent hover:bg-[var(--bg-hover)] text-[var(--text)]",
    danger: "bg-[#8a3030] hover:bg-[#a33b3b] text-white",
  }[variant]
  return (
    <button
      {...props}
      className={`inline-flex items-center justify-center rounded-lg px-3 py-2 text-sm font-medium transition active:scale-[0.98] disabled:cursor-not-allowed disabled:opacity-50 ${styles} ${props.className ?? ""}`}
    >
      {children}
    </button>
  )
}

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <section className={`nt-card p-4 ${className}`}>{children}</section>
}

export function Input(props: InputHTMLAttributes<HTMLInputElement>) {
  return <input {...props} className={`w-full rounded-lg border border-[var(--line)] bg-[var(--bg-input)] px-3 py-2 text-sm text-[var(--text)] outline-none focus:border-[var(--cyan)] ${props.className ?? ""}`} />
}

export function Select(props: SelectHTMLAttributes<HTMLSelectElement>) {
  return <select {...props} className={`w-full rounded-lg border border-[var(--line)] bg-[var(--bg-input)] px-3 py-2 text-sm text-[var(--text)] ${props.className ?? ""}`} />
}

export function TextArea(props: TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return <textarea {...props} className={`w-full rounded-lg border border-[var(--line)] bg-[var(--bg-input)] px-3 py-2 text-sm text-[var(--text)] ${props.className ?? ""}`} />
}

export function Banner({ children, tone = "info" }: { children: ReactNode; tone?: "info" | "warn" | "error" }) {
  const color = tone === "error" ? "border-[var(--red)] text-[var(--red)]" : tone === "warn" ? "border-[var(--amber)] text-[var(--amber)]" : "border-[var(--line)] text-[var(--text-soft)]"
  return <div className={`mb-4 rounded-lg border px-3 py-2 text-sm ${color}`}>{children}</div>
}

export function Skeleton({ className = "h-24" }: { className?: string }) {
  return <div className={`nt-skeleton rounded-xl ${className}`} />
}

export function EmptyState({ children }: { children: ReactNode }) {
  return <p className="text-sm text-[var(--muted)]">{children}</p>
}
