import { useEffect, useState } from "react"
import { api } from "../lib/api"
import { Banner, Card, PageHeader } from "../components/ui"

export function AboutPage() {
  const [about, setAbout] = useState<Record<string, unknown> | null>(null)

  useEffect(() => {
    api.about().then(setAbout).catch(() => setAbout(null))
  }, [])

  return (
    <div>
      <PageHeader title="Settings and methodology" subtitle="Dataset rules, model configuration, graph assumptions, and responsible-use limits." />
      <Banner tone="warn">If fraud is detected, the result says Fraud detected. BLOCK. Otherwise it says ALLOWED. The transaction is clear. Those sentences are review recommendations. NeuroTrace is a prototype decision-support tool. Synthetic labels and model outputs are not proof of fraud. A person must review every alert before any real-world action. The system does not block accounts or move money.</Banner>
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <h2 className="mb-2 text-sm font-medium">Ground truth</h2>
          <p className="text-sm leading-6 text-[var(--text-soft)]">
            The default standard demo plants coordinated rings and legitimate look-alikes: family device sharing, payroll, rent splitting, group collections, and friend circles.
            Some rings share devices and some do not. Mules rotate, transfers are slower, and ring sizes vary. The easy preset keeps the original planted rings.
            Across seeds 1 through 20, standard GraphSAGE held-out PR-AUC averaged 0.953 and the Random Forest averaged 0.655. Those figures are synthetic.
            A transaction is labeled fraudulent only when it belongs to a planted ring scenario. An account is labeled positive when it sends or receives a planted fraud transaction.
            Legitimate high-activity merchants, payroll accounts, and rent hubs are hard negatives and stay labeled normal. Missing uploaded labels are excluded from evaluation.
          </p>
        </Card>
        <Card>
          <h2 className="mb-2 text-sm font-medium">Why the graph model is included</h2>
          <p className="text-sm leading-6 text-[var(--text-soft)]">
            A per-account baseline sees only that account’s own counts and amounts. GraphSAGE also passes messages across transfer and shared-device edges,
            so an account can be scored in the context of the path around it. Both models use the same features, split, and test accounts.
          </p>
        </Card>
        <Card>
          <h2 className="mb-2 text-sm font-medium">Evaluation protocol</h2>
          <p className="text-sm leading-6 text-[var(--text-soft)]">
            Accounts are split into train, validation, and test. The scaler is fit on training accounts. The threshold is selected on validation F1.
            Test labels are not used for training or threshold selection. The graph snapshot is transductive: unlabeled structure of held-out accounts can be visible, and that assumption is disclosed.
            Ring holdout keeps one whole fraud ring out of training and validation. Ring ids choose that split and are not model features.
            Scoring a new file with a saved run does not report precision or recall.
          </p>
        </Card>
        <Card>
          <h2 className="mb-2 text-sm font-medium">Model configuration</h2>
          <pre className="overflow-auto text-xs text-[var(--text)]">{JSON.stringify(about?.model ?? { status: "API unavailable" }, null, 2)}</pre>
        </Card>
      </div>
      <Card className="mt-4">
        <h2 className="mb-2 text-sm font-medium">Limitations</h2>
        <ul className="list-disc space-y-2 pl-5 text-sm text-[var(--text-soft)]">
          <li>Demo labels are simulated scenario labels, not findings of criminal conduct.</li>
          <li>Uploaded files without labels can be stored and scored with a saved run. Supervised training still needs labels.</li>
          <li>Confirming or dismissing an alert carries forward only when a later run uses the same transaction content. A different file shows the earlier review as a hint.</li>
          <li>Likely cash-out accounts on a ring case are an inference from outbound transfers, not a finding.</li>
          <li>Explanations separate the model score from supporting graph context and do not claim causality.</li>
          <li>Metrics on this synthetic set must not be described as production payment-network accuracy.</li>
          <li>The published 20-seed comparison uses the same 60 GraphSAGE epochs as a normal detection run.</li>
        </ul>
      </Card>
    </div>
  )
}
