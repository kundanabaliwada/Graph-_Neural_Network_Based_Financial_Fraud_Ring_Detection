# NeuroTrace

Graph Neural Network-Based Financial Fraud Ring Detection and Investigation Platform.

NeuroTrace models payment activity as a graph of accounts, devices, beneficiaries, and transactions. A GraphSAGE model scores account-level fraud risk, a Random Forest baseline is evaluated on the same held-out accounts, and investigators review alerts with graph evidence. Alerts are investigative leads. They are not determinations of guilt.

## What the demo covers

1. Load the standard demo, the easier original preset, or upload a CSV.
2. Train GraphSAGE or the baseline on labeled data, or score a new file with a saved run. A transaction recommendation is `Fraud detected. BLOCK.` at or above the operating threshold, `HOLD. The transaction requires manual investigation.` from the hold threshold up to that operating threshold, or `ALLOWED. The transaction is clear.` below the hold threshold. These sentences are review recommendations derived from account scores. The prototype does not stop a live payment.
3. Inspect held-out precision, recall, F1, PR-AUC, ROC-AUC, Precision@K, confusion counts, curves, and hard-negative false positives. Scoring-only runs do not show those metrics.
4. Move the risk threshold and watch precision and recall change. Ring holdout retrains both models with one fraud ring kept out of training.
5. Review a ring case on one screen, follow the money path, and confirm or dismiss the ring with per-account overrides. Accounts without a ring stay on the alert list.
6. A dismissed or confirmed alert, and its note, carries forward when the same transaction content is scored again. A different file shows the earlier review only as a hint.
7. Review the audit history, the transaction monitor, and investigation-case status.
8. Ask NeuroTrace AI about a stored account, ring, or the latest run. Without `LLM_API_KEY`, the assistant answers from stored results and built-in notes.

## Architecture

```mermaid
flowchart LR
  UI[React investigation UI] --> API[FastAPI]
  API --> DB[(SQLite)]
  API --> GEN[Synthetic generator]
  API --> CSV[CSV validator]
  GEN --> GRAPH[Heterogeneous graph]
  CSV --> GRAPH
  GRAPH --> PROJ[Account projection]
  PROJ --> GNN[GraphSAGE]
  PROJ --> BASE[Random Forest]
  GNN --> ALERTS[Alerts and evidence]
  BASE --> ALERTS
  ALERTS --> UI
```

```mermaid
flowchart TD
  TX[Transactions] --> H[Account, device, beneficiary, transaction nodes]
  H --> E[SENT, RECEIVED, USED_DEVICE, LINKED_BENEFICIARY, PARTICIPATED_IN]
  H --> P[Account projection: transfer or shared device]
  P --> S[GraphSAGE message passing]
  TX --> F[Account features without labels]
  F --> S
  F --> B[Baseline classifier]
```

## Dataset schema

Required CSV columns:

- `transaction_id`
- `timestamp`
- `source_account`
- `destination_account`
- `amount`

Optional columns:

- `device_id` — if missing, NeuroTrace generates `DEV-DEFAULT-{source_account}`
- `beneficiary_id` — if missing, NeuroTrace generates `BEN-DEFAULT-{destination_account}`
- `channel` — defaults to `unknown`
- `is_fraud` — evaluation label only. Missing values are not treated as negative labels.

Uploads are rejected when required columns are missing, amounts are not positive numbers, timestamps are invalid, or transaction ids are duplicated. The upload limit is 5 MB and 50,000 rows. Uploaded content is parsed as CSV and is never executed.

## Ground truth

The demo generator is deterministic for a given seed. The default `standard` preset plants:

- ordinary retail accounts, including households that share a device and send each other ordinary payments
- legitimate high-activity merchants, payroll accounts, and rent hubs, marked as hard negatives
- payroll, rent splitting, group collections, and legitimate friend circles that reuse a similar transfer shape
- coordinated rings of size 8, 6, 9, and 5. Two rings share devices and two do not. Mules rotate, transfers span more than one day, and amounts overlap ordinary payments

The `easy` preset keeps the original generator: same-size rings, shared devices, and shorter transfer bursts.

A transaction label `is_fraud=1` is assigned only to planted ring transfers. An account label is positive when that account sends or receives at least one planted fraud transaction. Hard-negative merchants and legitimate hubs stay labeled normal even if they receive ordinary cover payments. Labels, ring ids, and scenario names are not model features.

These labels describe a simulation. They are not proof of criminality, and metrics on this dataset are not real-world banking accuracy.

## Machine learning methodology

GraphSAGE is implemented with PyTorch Geometric and performs actual training, validation, and inference. The baseline is a Random Forest on the same account features.

Features include transaction counts, amounts, counterparties, devices, beneficiaries, timing, amount spread, 24-hour velocity, pass-through ratio, repeated counterparties, shared-beneficiary peers, device-reuse peers, and recent activity. They do not include fraud labels, ring ids, or scenario names. GraphSAGE sees transfer and shared-device edges. Class imbalance is handled with a positive-class weight for GraphSAGE and balanced Random Forest weights. The model versions are `graphsage-v2` and `random-forest-v2`. A run saved under an earlier version must be retrained.

The heterogeneous evidence graph keeps four node types and directed typed edges. GraphSAGE runs on an account projection:

- two accounts are linked if a transfer connects them
- two accounts are linked if the same device originated payments for both, unless that device is a very large hub

This conversion is documented because GraphSAGE expects a homogeneous graph. Device, beneficiary, and transaction nodes remain available in the explorer and in alert evidence.

### Evaluation protocol

- Account labels are split into train, validation, and test with a fixed seed.
- The scaler is fit on training accounts only.
- The operating threshold is the validation threshold with the best F1.
- Test labels are not used for training or threshold selection.
- GraphSAGE and the baseline use the same split and the same test accounts.
- The demo graph is transductive: message passing can see edges and unlabeled features of validation and test accounts. Labels of those accounts stay hidden. This is structural visibility, not label leakage.
- The synthetic file is one observation window. The graph uses transactions at or before the dataset’s latest timestamp. A production system should rebuild the snapshot at prediction time and exclude later edges.

Reported metrics: precision, recall, F1, PR-AUC / average precision, ROC-AUC, sampled precision-recall and ROC curves, Precision@K, Precision@10, confusion matrix, false-positive count, hard-negative false-positive rate, and a threshold sweep. Undefined metrics are shown as undefined. The published 20-seed report below was measured before the v2 feature set and should be read as the earlier benchmark, not as a new v2 score.

Ring holdout is a separate check. One whole fraud ring is kept out of training and validation, together with a sample of negative accounts. The remaining accounts are split for training and threshold selection. `POST /api/datasets/{id}/ring-holdout` runs that check for a demo dataset that stores ring ids.

Scoring a new file with a saved model, scaler, and threshold does not train and does not report precision or recall. A feature-name, scaler, or model-version mismatch is rejected.

### 20-seed comparison

`backend/scripts/seed_benchmark.py` trains both models on seeds 1 through 20 with 60 GraphSAGE epochs. Full tables are in `backend/reports/seed_benchmark.md`.

On the easy preset, GraphSAGE held-out precision, recall, and PR-AUC were 1.0 on every seed. The Random Forest mean PR-AUC was 0.9752, and its worst recall was 0.2857.

On the standard preset, GraphSAGE mean precision, recall, and PR-AUC were 0.9437, 0.8217, and 0.9525. The worst GraphSAGE seed was 0.6667 precision, 0.5000 recall, and 0.7909 PR-AUC. The Random Forest means were 0.5215, 0.6100, and 0.6550. On seeds 1, 2, and 19 the Random Forest recall was higher than GraphSAGE recall. The generator and the models were not retuned after those scores.

Standard ring holdout kept GraphSAGE precision at 1.0 on these seeds. GraphSAGE recall averaged 0.8149, with a worst seed of 0.2222.

### Why graph learning is included

A per-account classifier can notice unusual amounts or counts, but a mule chain is defined by who pays whom, which devices are reused, and how funds move toward a cash-out. GraphSAGE updates an account representation with messages from those neighbors. The evaluation page shows both models on the same held-out accounts so the comparison is measurable rather than assumed.

## Investigation assistant

Set `LLM_API_KEY` only if you want model-written answers. The backend reads `.env` from the project root even when the API is started from `backend/`. Defaults are `LLM_PROVIDER=gemini`, `LLM_BASE_URL=https://generativelanguage.googleapis.com`, and `LLM_MODEL=gemini-2.5-flash`. If the provider rejects that model for a new key, set `LLM_MODEL` to the model name the provider returns. An OpenAI-compatible endpoint works with `LLM_PROVIDER=openai`. Without a key, or if the provider call fails, the assistant answers from stored results and built-in notes. The status indicator reports AI Connected, Knowledge Mode, or Service Unavailable. The assistant can look up stored accounts and rings, summarize the latest run, and explain the platform. It cannot confirm a case or change a payment decision. Create a Gemini key in Google AI Studio. Keep the key in `.env` or the process environment. Do not put it in frontend code.

## Local setup

Python 3.12 and Node 22 are sufficient.

```bash
cp .env.example .env
python3 -m venv backend/.venv
backend/.venv/bin/pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
backend/.venv/bin/pip install -r backend/requirements.txt
cd backend && ../backend/.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 43128
```

In another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:43127`. The Vite dev server proxies `/api` to the backend.

## Docker

From the repository root:

```bash
docker compose up --build
```

The first build installs the CPU PyTorch stack and can take several minutes. When both services are healthy:

- UI: `http://127.0.0.1:8080`
- API health through the UI proxy: `http://127.0.0.1:8080/api/health`
- API docs: `http://127.0.0.1:8080/docs`

Nginx serves the production frontend and proxies `/api` to the backend. Compose sets `DATA_DIR=/data` and `DATABASE_URL=sqlite:////data/neurotrace.db`. Compose also passes `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` into the backend container from the host environment or the project `.env` file. The key is not copied into the frontend image.

SQLite, uploaded datasets, and run artifacts persist in the `neurotrace-data` volume across container restarts. To stop the stack without deleting data:

```bash
docker compose down
```

To delete the persisted database and start empty:

```bash
docker compose down -v
```

If port 8080 is already in use, change the host port in `docker-compose.yml` and add that origin to `CORS_ORIGINS`.

## Tests

```bash
cd backend && .venv/bin/pytest -q
cd frontend && npm test
```

## API

Interactive docs: `/docs`.

- `GET /api/health`
- `POST /api/datasets/demo` with optional `preset` of `standard` or `easy`
- `POST /api/datasets/upload`
- `GET /api/datasets`
- `GET /api/datasets/{id}/preview`
- `POST /api/datasets/{id}/validate`
- `POST /api/datasets/{id}/ring-holdout`
- `POST /api/runs` with optional `source_run_id` to score with a saved run
- `GET /api/runs/{id}/metrics`
- `GET /api/runs/{id}/threshold-sweep`
- `GET /api/runs/{id}/graph`
- `GET /api/runs/{id}/accounts/{account_id}`
- `GET /api/runs/{id}/paths`
- `GET /api/alerts`
- `GET /api/alerts/{id}`
- `POST /api/alerts/{id}/decision`
- `POST /api/alerts/{id}/notes`
- `GET /api/runs/{id}/cases`
- `GET /api/runs/{id}/cases/{ring_id}`
- `POST /api/runs/{id}/cases/{ring_id}/decision`
- `GET /api/audit`
- `GET /api/overview`
- `GET /api/runs/{id}/transactions`
- `GET /api/cases`
- `POST /api/cases/{case_id}`
- `POST /api/cases/{case_id}/notes`
- `GET /api/policy` and `POST /api/policy`
- `GET /api/auth/status` and `POST /api/auth/login`
- `GET /api/assistant/status`
- `POST /api/assistant/chat`
- `GET /api/assistant/history` and `DELETE /api/assistant/history`

## Three-minute judge demo

1. Open Overview and click **Load demo and run GraphSAGE**. The default demo is the standard preset.
2. Open Evaluation and compare GraphSAGE with the Random Forest on the held-out test split. Move the threshold slider. **Evaluate a held-out ring** retrains both models with one ring left out.
3. Open Ring cases, review a ring of 8, and confirm or dismiss it. Override one account if the ring decision should not apply to that account.
4. Open Alerts, inspect the money path and shared devices, add a note, and dismiss the alert. Run detection again on the same demo seed and confirm the alert stays dismissed with its note.
5. Open **View in Explorer** from the alert and confirm the same run, ring, and account are selected.
6. On Data, upload an unlabeled CSV. Train on the labeled demo, then score the unlabeled file with that saved run. Evaluation should say precision and recall are not reported.
7. Confirm the audit timeline recorded the decisions.

## Deployment notes

For a single VM, run Docker Compose behind HTTPS with a reverse proxy such as Caddy or Nginx. Keep the database volume on persistent disk. Set `CORS_ORIGINS` to the browser origin if the UI and API are hosted separately. If they are split, build the frontend with `VITE_API_BASE_URL` pointing at the API origin, and allow that origin in CORS. Do not commit `.env` files or database credentials.

SQLite is the default for simple deployment. The SQLAlchemy models use portable column types so the same schema can move to PostgreSQL by changing `DATABASE_URL`.

## Responsible use

NeuroTrace is a prototype decision-support tool. Synthetic labels and model outputs are not proof of fraud. Require human review before any real-world action. The application does not block accounts or move money.

## Not finished or not rechecked here

- The 20-seed report covers seeds 1 through 20 at 60 epochs. It is not a claim about other seeds or about real payment data.
- Ring holdout needs stored ring ids. Uploaded files are rejected for that check.
- Docker images are not rebuilt by this note. A running container keeps the previous build until it is rebuilt.
- The app recommends `BLOCK`, `HOLD`, or `ALLOWED`. It does not stop a payment or move money.
- Detection still runs inside the request. There is no separate job queue.
- GraphSAGE explanations use neighborhood context and feature gaps. GNNExplainer is not included.
- Local password sign-in stays off unless `AUTH_REQUIRED=true` and role passwords are set.
- NeuroTrace AI writes model prose only when `LLM_API_KEY` is set. Otherwise it returns retrieved facts.
- Connected components still assign ring ids. Louvain communities and the ring risk score are evidence. A group is not labeled a confirmed fraud ring from connectivity alone.

## Screenshots

After the stack is running, capture Overview, Evaluation, Ring cases, Ring Explorer, and Alerts from the browser. Those screens read live API results rather than static mock metrics.
