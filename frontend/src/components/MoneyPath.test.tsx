import { render, screen } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import { MoneyPath } from "./MoneyPath"

describe("MoneyPath", () => {
  it("draws accounts, amounts, and times from the stored path", () => {
    render(
      <MoneyPath
        steps={[{ transaction_id: "TX1", timestamp: "2026-01-11T15:11:00Z", source_account: "ACC-A", destination_account: "ACC-B", amount: 49.82 }]}
      />,
    )
    expect(screen.getByText("ACC-A")).toBeInTheDocument()
    expect(screen.getByText("ACC-B")).toBeInTheDocument()
    expect(screen.getByText("ACC-A → ACC-B · 49.82 · 15:11 · TX1")).toBeInTheDocument()
  })
})
