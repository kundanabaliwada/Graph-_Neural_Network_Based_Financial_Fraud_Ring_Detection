import { describe, expect, it } from "vitest"
import { formatMetric } from "./format"

describe("formatMetric", () => {
  it("reports undefined metrics honestly", () => {
    expect(formatMetric(null)).toBe("undefined")
    expect(formatMetric(0.81234)).toBe("0.812")
  })
})
