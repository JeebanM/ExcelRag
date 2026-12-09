# ExcelRAG — Token-Efficient Financial Data Retrieval & Analytics

ExcelRAG is a production-oriented financial analytics platform designed to query 365 daily profit Excel files (`2026-01-01` to `2026-12-31`) without sending spreadsheet payloads to an LLM or relying on LLM arithmetic.

## Architecture

```text
Google Drive / Local Excel Files (.xlsx, .xls)
  -> Three-Layer Excel Validation & Extraction (Pandas + OpenPyXL / xlrd)
  -> PostgreSQL (daily_profits with unique index ix_daily_profits_date)
  -> Gemini API (NL -> Strictly Validated Structured JSON Parameters)
  -> Parameterized SQL Date-Range Retrieval Engine
  -> Deterministic Python Financial Calculation Engine (SUM, AVG, MIN, MAX, COUNT)
  -> Deterministic Response + Gemini Usage Token Telemetry -> React SaaS Dashboard
```

### Key Engineering Principles
1. **Strict Module Separation**: `config`, `database`, `ingestion`, `retrieval`, `llm`, `calculation`, `analytics`, `pipeline`, `rag`, and `api` are isolated packages under `backend/app/`.
2. **Zero LLM Arithmetic**: Gemini is used solely to parse natural-language questions into validated JSON query parameters (`intent`, `aggregation_type`, `start_date`, `end_date`, `year`). All financial math executes deterministically in Python using `Decimal`.
3. **Token Efficiency**: Spreadsheet files are never uploaded to Gemini; final responses are formatted deterministically in Python without a second LLM call. Actual Gemini `usage` metadata (`total_input_tokens`, `total_output_tokens`, `total_tokens`) is tracked in PostgreSQL `query_analytics`.
4. **Dynamic Pipeline Control & Gemini 503 Resilience**: Every subsystem (LLM routing/fallback, embeddings, Excel chunking, hybrid/MMR/BM25 retrieval, reranking, context management, deterministic query optimization, and circuit breakers) is DB-versioned and hot-configurable from **Pipeline Settings** in the React dashboard. Per-model circuit breakers (`CLOSED`/`OPEN`/`HALF_OPEN`), `Retry-After`-aware exponential backoff, and automatic verified fallback (`gemini-3.5-flash-lite` on `gemini-3.8-flash` 503/timeout) handle transient outages cleanly.
5. **Three-Layer Excel Validation**: Every `.xlsx` / `.xls` file is validated across extension, MIME type (including explicitly permitted generic binary MIME types), and corresponding engine parsing (`openpyxl` for `.xlsx`, `xlrd` for `.xls`), enforcing one daily record per file and unique dates in `2026-01-01..2026-12-31`.
6. **Safe Cloud Sync**: Unchanged files are skipped by modification timestamp; DB deletions run only inside a transaction after a complete, error-free Drive folder listing.

---

## Project Structure

```text
E:\excelRAG\
├── .env.example
├── docker-compose.yml
├── README.md
├── backend/
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py
│   │   ├── config/settings.py
│   │   ├── database/{models.py, session.py, init_db.py, repository.py}
│   │   ├── ingestion/{excel_generator.py, excel_processor.py, drive_client.py, sync_service.py}
│   │   ├── llm/query_parser.py
│   │   ├── retrieval/date_retriever.py
│   │   ├── calculation/calculator.py
│   │   ├── analytics/tracker.py
│   │   └── api/{health.py, ingestion.py, records.py, query.py, analytics.py}
│   └── tests/
└── frontend/
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── services/api.js
        ├── utils/formatters.js
        └── components/
```

---

## Local Setup & Execution

### 1. Environment Variables
Copy `.env.example` to `.env` (already initialized for local dev) and configure secrets:

```bash
cp .env.example .env
```

Set at minimum:
- `GEMINI_API_KEY`: Your Google Gemini API key (backend only; never exposed to React).
- `GEMINI_MODEL`: Verified primary Gemini model ID (default: `gemini-3.8-flash`).
- `GEMINI_FALLBACK_MODEL`: Verified fallback model for transient 503/timeout recovery (default: `gemini-3.5-flash-lite`).
- `GEMINI_TIMEOUT`, `GEMINI_MAX_RETRIES`, `GEMINI_INITIAL_BACKOFF`, `GEMINI_MAX_BACKOFF`, `CIRCUIT_BREAKER_FAILURE_THRESHOLD`, `CIRCUIT_BREAKER_RECOVERY_SECONDS`: Resilience and circuit-breaker defaults.
- `DATABASE_URL`: PostgreSQL connection URL (default uses Docker Compose on port `5433`).

### Option A: Full-Stack Docker Compose (Recommended)
Run PostgreSQL, FastAPI, and the Nginx-served React dashboard together in containers:

```bash
docker compose up -d --build
```

- Frontend (Nginx): `http://localhost:5173`
- Backend API (FastAPI): `http://localhost:8000` (docs: `http://localhost:8000/docs`)
- PostgreSQL 17: `localhost:5433` (internal container network: `postgres:5432`)

Check container status and logs:
```bash
docker compose ps
docker compose logs -f backend
```

### Option B: Local Host Development (Python + Node)

#### 1. Start PostgreSQL via Docker Compose
```bash
docker compose up -d postgres
```

### 3. Backend Setup & Run
```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: generate 365 sample 2026 Excel files (Rs. 1..365, sum = Rs. 66,795)
python -m app.ingestion.excel_generator

# Start FastAPI server
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Frontend Setup & Run
```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` requests to `http://localhost:8000`.

---

## Google Drive OAuth 2.0 Integration Setup (Backend Only)

OAuth 2.0 User Account authentication (`GOOGLE_AUTH_MODE=oauth`) is the primary and default authentication mode so ExcelRAG can connect directly to your personal Google Drive (`https://www.googleapis.com/auth/drive.readonly`).

1. **Configure a Google Cloud Project**:
   - Open [Google Cloud Console](https://console.cloud.google.com/) and create or select a project.
2. **Enable Google Drive API**:
   - Navigate to **APIs & Services → Library**, search for **Google Drive API**, and click **Enable**.
   - Under **APIs & Services → OAuth consent screen**, configure your app (External or Internal) and add your Google account under **Test users** while in testing mode.
3. **Create an OAuth 2.0 Web Client**:
   - Go to **APIs & Services → Credentials → Create Credentials → OAuth client ID** and choose **Web application**.
4. **Configure Authorized JavaScript Origins**:
   - Add: `http://localhost:5173`
5. **Configure Authorized Redirect URI**:
   - Add: `http://localhost:8000/api/drive/oauth/callback`
6. **Download the OAuth Client JSON**:
   - Download the generated client secret JSON file from Google Cloud Console.
7. **Save the Client JSON to Backend Credentials**:
   - Save the file to `backend/credentials/oauth-client.json` (the `credentials/` directory is gitignored).
8. **Configure `.env`**:
   ```env
   GOOGLE_AUTH_MODE=oauth
   GOOGLE_SERVICE_ACCOUNT_FILE=
   GOOGLE_OAUTH_CLIENT_SECRETS_FILE=credentials/oauth-client.json
   GOOGLE_OAUTH_TOKEN_FILE=credentials/google_oauth_token.json
   GOOGLE_OAUTH_REDIRECT_URI=http://localhost:8000/api/drive/oauth/callback
   GOOGLE_DRIVE_FOLDER_ID=<your-drive-folder-id>
   FRONTEND_URL=http://localhost:5173
   ```
   - Optional alternative modes supported in `.env`: `GOOGLE_AUTH_MODE=service_account` (requires `GOOGLE_SERVICE_ACCOUNT_FILE`) or `GOOGLE_AUTH_MODE=local` (offline local Excel directory only).
9. **Connect Google Drive**:
   - Start backend + frontend, open `http://localhost:5173`, go to **Drive & Ingestion**, and click **Connect Google Drive** to complete Google's consent screen. Tokens are stored strictly on the backend (`backend/credentials/google_oauth_token.json`) and automatically refreshed when expired.
10. **Run Synchronization**:
    - Paste your Google Drive Folder ID, click **Save**, and click **Sync Google Drive** to ingest `.xlsx` / `.xls` files incrementally into PostgreSQL.

Never place `.env`, OAuth client secrets, or token files in `frontend/` or commit them to version control.

---

## Running Tests

```bash
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

Frontend production build check:
```bash
cd frontend
npm run build
```

### Benchmark Dataset Totals Verified by Tests
- First 7 days of January (`2026-01-01`..`2026-01-07`): **Rs. 28**
- First 10 days of January (`2026-01-01`..`2026-01-10`): **Rs. 55**
- Entire January (`2026-01-01`..`2026-01-31`): **Rs. 496**
- Entire 2026 year (`2026-01-01`..`2026-12-31`): **Rs. 66,795**

---

## Production Deployment Notes
1. Build frontend assets (`npm run build` -> `frontend/dist/`) and serve via Nginx/Caddy or static CDN, proxying `/api/*` to the FastAPI Uvicorn/Gunicorn service.
2. Provision managed PostgreSQL 17, inject `.env` secrets via your secrets manager, and restrict `CORS_ORIGINS` to your production domain.
3. Run FastAPI behind TLS with multiple Uvicorn workers (`uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 2`).
