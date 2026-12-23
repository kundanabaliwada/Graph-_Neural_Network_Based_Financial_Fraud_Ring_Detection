import type { ReactNode } from "react"

function inline(text: string, keyPrefix: string): ReactNode[] {
  const nodes: ReactNode[] = []
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*)/g
  let last = 0
  let index = 0
  for (const match of text.matchAll(pattern)) {
    const start = match.index ?? 0
    if (start > last) nodes.push(text.slice(last, start))
    const token = match[0]
    if (token.startsWith("`")) {
      nodes.push(<code key={`${keyPrefix}-${index}`} className="rounded bg-[var(--bg-input)] px-1 py-0.5 text-[0.85em]">{token.slice(1, -1)}</code>)
    } else if (token.startsWith("**")) {
      nodes.push(<strong key={`${keyPrefix}-${index}`}>{token.slice(2, -2)}</strong>)
    } else {
      nodes.push(<em key={`${keyPrefix}-${index}`}>{token.slice(1, -1)}</em>)
    }
    index += 1
    last = start + token.length
  }
  if (last < text.length) nodes.push(text.slice(last))
  return nodes
}

export function Markdown({ text }: { text: string }) {
  const blocks: ReactNode[] = []
  const rawLines = text.replace(/\r\n/g, "\n").split("\n")
  const lines: string[] = []
  for (const line of rawLines) {
    const previous = lines[lines.length - 1]
    const openBold = previous ? (previous.match(/\*\*/g) || []).length % 2 === 1 : false
    if (openBold && line.trim() && !line.startsWith("```")) lines[lines.length - 1] = `${previous} ${line.trim()}`
    else lines.push(line)
  }
  let index = 0
  while (index < lines.length) {
    const line = lines[index]
    if (line.startsWith("```")) {
      const code: string[] = []
      index += 1
      while (index < lines.length && !lines[index].startsWith("```")) {
        code.push(lines[index])
        index += 1
      }
      blocks.push(
        <pre key={`code-${index}`} className="overflow-x-auto rounded-lg bg-[var(--bg-input)] p-2 text-xs">
          <code>{code.join("\n")}</code>
        </pre>,
      )
      index += 1
      continue
    }
    if (/^\s*[-*]\s+/.test(line)) {
      const items: string[] = []
      while (index < lines.length && /^\s*[-*]\s+/.test(lines[index])) {
        items.push(lines[index].replace(/^\s*[-*]\s+/, ""))
        index += 1
      }
      blocks.push(
        <ul key={`list-${index}`} className="list-disc space-y-1 pl-4">
          {items.map((item, itemIndex) => <li key={itemIndex}>{inline(item, `li-${index}-${itemIndex}`)}</li>)}
        </ul>,
      )
      continue
    }
    if (!line.trim()) {
      index += 1
      continue
    }
    const heading = /^(#{1,3})\s+(.*)$/.exec(line)
    if (heading) {
      blocks.push(<p key={`h-${index}`} className="font-medium">{inline(heading[2], `h-${index}`)}</p>)
      index += 1
      continue
    }
    blocks.push(<p key={`p-${index}`}>{inline(line, `p-${index}`)}</p>)
    index += 1
  }
  return <div className="space-y-2">{blocks}</div>
}
