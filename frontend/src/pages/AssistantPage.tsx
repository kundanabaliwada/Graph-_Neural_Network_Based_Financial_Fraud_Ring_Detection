import { AssistantPanel } from "../components/AssistantPanel"
import { Banner, PageHeader } from "../components/ui"

export function AssistantPage() {
  return (
    <div>
      <PageHeader
        title="NeuroTrace AI"
        subtitle="The assistant looks up stored accounts, rings, alerts, and evaluation results. It does not confirm fraud or change a case."
      />
      <Banner>Investigation answers use stored accounts, rings, alerts, and evaluation results. A language model is used only when the assistant status says AI Connected.</Banner>
      <AssistantPanel open onOpen={() => undefined} onClose={() => undefined} fullPage />
    </div>
  )
}
