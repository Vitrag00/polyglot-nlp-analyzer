# Communication Analyzer

This project has:
- A FastAPI backend in `backend` (NLP analysis API)
- A React + Vite frontend in `dialog-decode` (UI)

## Prerequisites

- Python 3.10+
- Node.js 18+ and npm

## 1) Install dependencies

From project root:

```powershell
# Backend dependencies
python -m pip install -r .\backend\requirements.txt

# Frontend dependencies
cd .\dialog-decode
npm install
cd ..
```

## 2) Run the project (development)

Open **two terminals** from project root (`D:\Communication Analyser`).

### Terminal 1: start backend API

```powershell
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Backend endpoints:
- Health: `http://127.0.0.1:8000/health`
- Analyze: `POST http://127.0.0.1:8000/analyze`

### Terminal 2: start frontend

```powershell
cd .\dialog-decode
npm run dev
```

Frontend URL:
- `http://localhost:8080/`

The frontend uses a Vite proxy so requests to `/api/analyze` are forwarded to the backend.

## 3) Build frontend (optional)

```powershell
cd .\dialog-decode
npm run build
```

## Quick API test (optional)

Run from project root while backend is running:

```powershell
python -c "import requests; r=requests.post('http://127.0.0.1:8000/analyze', json={'text':'Hello I am very happy today'}); print(r.status_code); print(r.json()['response_final'])"
```

Expected:
- Status code `200`
- A generated `response_final` string

## Common issues

- Port busy:
  - Backend port `8000` in use -> change `--port` in uvicorn command.
  - Frontend port `8080` in use -> update `server.port` in `dialog-decode/vite.config.ts`.
- If backend is not running, frontend still works using its built-in mock fallback.

## Results & Evaluation

- Accuracy: `N/A (not computed in current notebook)`
- Precision: `N/A (not computed in current notebook)`
- Recall: `N/A (not computed in current notebook)`
- F1 Score: `N/A (not computed in current notebook)`

- Overall correct predictions: Not available yet because the current pipeline is inference-focused (real-time analysis), not benchmarked on a labeled test set.
- Positive predictive value (Precision): Not measured.
- Sensitivity / True positive rate (Recall): Not measured.
- Harmonic mean (F1): Not measured.

### Confusion Matrix / Chart

- Not generated in current notebook.
- To add this, evaluate each task (sentiment, intent, sarcasm, emotion) on labeled ground-truth datasets and compute per-task confusion matrices.
