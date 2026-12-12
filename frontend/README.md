# ReplayLens AI — Next.js Frontend

The full application UI for ReplayLens AI (Next.js App Router + TypeScript).
It talks to the FastAPI backend in the repository root.

## Run

Start the backend first (from the repository root):

```bash
uvicorn app.main:app --reload   # http://127.0.0.1:8000
```

Then, in this folder:

```bash
npm install
npm run dev        # http://localhost:3000
npm run build      # production build check
npm run start      # serve the production build
```

Set `NEXT_PUBLIC_API_URL` (see `.env.example`) if the backend runs
elsewhere; the default is `http://127.0.0.1:8000`. The backend allows the
`localhost:3000` / `127.0.0.1:3000` origins via CORS.

## What it does

- Trace list with search, status filter, and flagged-only toggle
- Trace replay timeline (prompt / tool / retrieval / output) with
  retrieved evidence per step
- One-click judging; flagged claims shown with kind, reason, and
  evidence overlap; groundedness score bar
- Metrics strip and failure-kind breakdown
- Regression tests: run a candidate answer, see persisted run history
- Live health indicator (API version, store, active judge); clear
  API-down message with the backend start command

Local MVP UI — no auth, no production deployment claimed.
