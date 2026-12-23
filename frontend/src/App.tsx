import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom"
import { Banner, PageHeader } from "./components/ui"
import { Layout } from "./components/Layout"
import { AlertsPage } from "./pages/AlertsPage"
import { AssistantPage } from "./pages/AssistantPage"
import { AuditPage } from "./pages/AuditPage"
import { CasesPage } from "./pages/CasesPage"
import { DataPage } from "./pages/DataPage"
import { DetectionPage } from "./pages/DetectionPage"
import { EvaluationPage } from "./pages/EvaluationPage"
import { ExplorerPage } from "./pages/ExplorerPage"
import { MonitorPage } from "./pages/MonitorPage"
import { OverviewPage } from "./pages/OverviewPage"
import { SettingsPage } from "./pages/SettingsPage"

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<OverviewPage />} />
          <Route path="/data" element={<DataPage />} />
          <Route path="/detection" element={<DetectionPage />} />
          <Route path="/monitor" element={<MonitorPage />} />
          <Route path="/explorer" element={<ExplorerPage />} />
          <Route path="/cases" element={<CasesPage />} />
          <Route path="/alerts" element={<AlertsPage />} />
          <Route path="/assistant" element={<AssistantPage />} />
          <Route path="/evaluation" element={<EvaluationPage />} />
          <Route path="/audit" element={<AuditPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="/about" element={<Navigate to="/settings" replace />} />
          <Route path="*" element={<><PageHeader title="Page not found" subtitle="This address is not part of the investigation workspace." /><Banner>Open Overview, Transaction Monitor, or Investigation Cases from the sidebar.</Banner></>} />
        </Route>
      </Routes>
    </BrowserRouter>
  )
}
