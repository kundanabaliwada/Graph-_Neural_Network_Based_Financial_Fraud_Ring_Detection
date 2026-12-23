# NeuroTrace – Graph Neural Network-Based Financial Fraud Ring Detection

An AI-powered financial fraud detection and investigation platform that uses Graph Neural Networks (GraphSAGE), Random Forest classification, and transaction network analysis to identify suspicious accounts and coordinated fraud rings.

## 1. Project Overview

NeuroTrace models financial transactions as a graph containing accounts, devices, beneficiaries, and transactions.

It uses:
- **GraphSAGE:** Learns relationships and behavioral patterns between connected accounts.
- **Random Forest:** Provides a traditional machine learning baseline.
- **Graph Analysis:** Identifies suspicious transaction relationships and potential fraud rings.
- **Investigation Dashboard:** Helps investigators examine alerts, transaction paths, and supporting evidence.
- **AI Assistant:** Provides explanations and information about stored accounts, rings, and detection results.

The platform is designed as a decision-support prototype. Its alerts are investigative leads, not proof of criminal activity.

## 2. Key Features

- Transaction dataset upload through CSV.
- Synthetic financial fraud dataset generation.
- Graph-based fraud detection using GraphSAGE.
- Random Forest baseline comparison.
- Account-level fraud risk scoring.
- Fraud ring and suspicious relationship identification.
- Transaction path and shared-device analysis.
- Precision, Recall, F1-score, PR-AUC, and ROC-AUC evaluation.
- Adjustable fraud detection thresholds.
- Alert management and investigation workflow.
- Audit history and investigation notes.
- AI-powered investigation assistant.
- Docker-based deployment support.

## 3. Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, JavaScript, HTML, CSS |
| Backend | Python, FastAPI |
| Machine Learning | PyTorch, Scikit-learn |
| Graph Learning | GraphSAGE, PyTorch Geometric |
| Graph Analysis | NetworkX |
| Database | SQLite, SQLAlchemy |
| API Testing | FastAPI Swagger UI |
| Deployment | Docker, Docker Compose |
| Version Control | Git, GitHub |

## 4. System Architecture

```mermaid
flowchart TD
    A[Transaction Dataset] --> B[Data Validation]
    B --> C[Graph Construction]
    C --> D[Feature Engineering]
    D --> E[GraphSAGE Model]
    D --> F[Random Forest Model]
    E --> G[Fraud Risk Scoring]
    F --> G
    G --> H[Fraud Alerts]
    H --> I[Investigation Dashboard]
    I --> J[Investigation and Audit]
    I --> K[AI Assistant]
```

## 5. Fraud Detection Workflow

1. Upload a financial transaction dataset or load a synthetic dataset.
2. Validate transaction records and required columns.
3. Construct a graph representing accounts, transactions, devices, and beneficiaries.
4. Extract behavioral and graph-based features.
5. Train GraphSAGE and Random Forest models.
6. Evaluate both models using held-out test data.
7. Generate account-level fraud risk scores.
8. Identify suspicious relationships and potential fraud rings.
9. Display alerts and supporting graph evidence.
10. Allow investigators to review, confirm, or dismiss alerts.

## 6. Machine Learning Methodology

### GraphSAGE

GraphSAGE is a Graph Neural Network technique that learns account representations by aggregating information from neighboring nodes.

It helps identify suspicious patterns that may not be visible through individual transaction attributes alone.

### Random Forest

Random Forest is used as a traditional machine learning baseline. It learns patterns from engineered account-level features and provides a comparison against GraphSAGE.

### Model Evaluation

The project evaluates:

- Accuracy
- Precision
- Recall
- F1-score
- PR-AUC
- ROC-AUC
- Precision@K
- Confusion Matrix
- False Positive Analysis

Both models are evaluated using the same held-out accounts to make the comparison meaningful.

## 7. Dataset Schema

The application accepts CSV files containing the following required columns:

| Column | Description |
|---|---|
| transaction_id | Unique transaction identifier |
| timestamp | Transaction date and time |
| source_account | Account initiating the transaction |
| destination_account | Account receiving the transaction |
| amount | Transaction amount |

Optional columns:

- `device_id`
- `beneficiary_id`
- `channel`
- `is_fraud`

The `is_fraud` column is used as an evaluation label, not as a model input.

The demo dataset contains synthetic transactions and planted fraud-ring scenarios. These labels do not represent real-world banking accuracy.

## 8. Project Structure

```text
NeuroTrace/
│
├── backend/
│   ├── app/
│   ├── requirements.txt
│   └── scripts/
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── samples/
│
├── docker-compose.yml
├── .dockerignore
├── .env.example
├── .gitignore
└── README.md
```

## 9. Installation and Setup

### Prerequisites

- Python 3.12
- Node.js 22
- npm
- Git
- Docker (optional)

### Step 1: Clone the repository

```bash
git clone https://github.com/kundanabaliwada/Graph-_Neural_Network_Based_Financial_Fraud_Ring_Detection.git
cd Graph-_Neural_Network_Based_Financial_Fraud_Ring_Detection
```

### Step 2: Configure environment variables

```bash
copy .env.example .env
```

Configure the required variables in `.env` if needed.

Never commit real API keys or credentials.

### Step 3: Set up the backend

From the repository root:

```bash
python -m venv backend/.venv
```

Activate the environment on Windows:

```cmd
backend\.venv\Scripts\activate
```

Install PyTorch CPU version:

```bash
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
```

Install backend dependencies:

```bash
python -m pip install -r backend/requirements.txt
```

Start the backend from the backend directory:

```cmd
cd backend
python -m uvicorn app.main:app --host 127.0.0.1 --port 43128
```

Backend API:

`http://127.0.0.1:43128`

Swagger documentation:

`http://127.0.0.1:43128/docs`

### Step 4: Set up the frontend

Open another terminal:

```cmd
cd frontend
npm install
npm run dev
```

Open the frontend URL displayed by Vite in the terminal.

## 10. Docker Deployment

From the project root:

```bash
docker compose up --build
```

When the containers are healthy:

- Frontend: `http://127.0.0.1:8080`
- Backend health: `http://127.0.0.1:8080/api/health`
- API documentation: `http://127.0.0.1:8080/docs`

To stop the containers:

```bash
docker compose down
```

## 11. API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Health check |
| POST | `/api/datasets/demo` | Generate demo dataset |
| POST | `/api/datasets/upload` | Upload CSV dataset |
| GET | `/api/datasets` | List datasets |
| POST | `/api/runs` | Execute fraud detection |
| GET | `/api/alerts` | Retrieve alerts |
| GET | `/api/audit` | Retrieve audit history |
| GET | `/api/overview` | Dashboard overview |
| POST | `/api/assistant/chat` | Chat with AI assistant |
| GET | `/api/assistant/status` | Check assistant status |

For the complete API documentation, access `/docs` after starting the backend.

## 12. Investigation Assistant

NeuroTrace includes an AI-assisted investigation interface.

It can:
- Explain stored account information.
- Summarize fraud detection results.
- Provide information about suspicious rings.
- Explain platform functionality.

Model-generated responses require an external LLM API key. Without one, the assistant operates using stored results and built-in knowledge.

Keep API keys in backend environment variables, never in frontend code.

## 13. Limitations

- Synthetic datasets cannot fully represent real-world financial fraud.
- GraphSAGE performance depends on graph quality and available features.
- False positives may occur.
- Detection is performed within the application request rather than through a separate job queue.
- The prototype does not automatically block transactions or freeze accounts.
- Model explanations are based on neighborhood context and engineered features.
- Real-world deployment requires additional security, privacy, compliance, and scalability measures.

## 14. Responsible Use

NeuroTrace is a fraud detection and investigation prototype.

Model predictions should not be treated as definitive evidence of criminal activity. Human investigators must review alerts and supporting evidence before making decisions.

The application does not execute financial transactions or automatically block accounts.

## 15. Future Enhancements

- Real-time transaction stream processing.
- PostgreSQL integration.
- Scalable graph database integration.
- Advanced graph explanation techniques.
- Automated background model training.
- Improved model monitoring and drift detection.
- Role-based access control and stronger authentication.
- Production-grade deployment and security.

## 16. Screenshots

Add screenshots of the following modules after running the application:

- Dashboard Overview
- Fraud Detection Results
- Model Evaluation
- Fraud Ring Investigation
- Transaction Graph Explorer
- Alerts and Audit History
- AI Investigation Assistant

## 17. Contributors

**Project:** Graph Neural Network-Based Financial Fraud Ring Detection

**Repository:** [GitHub Repository](https://github.com/kundanabaliwada/Graph-_Neural_Network_Based_Financial_Fraud_Ring_Detection)

---

**NeuroTrace – Detecting suspicious financial networks through Graph Neural Networks and intelligent investigation.**