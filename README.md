# Full-Stack Machine Learning Application

ML Studio is a local FastAPI and React/Vite application for CSV upload, analysis, model training, evaluation, and prediction.

## Run locally

1. Copy the example environment files before adding local values:

   - `Copy-Item backend/.env.example backend/.env`
   - `Copy-Item frontend/.env.example frontend/.env`

   On macOS/Linux, use `cp` instead. `.env` files are deliberately ignored by Git. Never put private keys or production credentials in the frontend `.env`: Vite exposes every `VITE_*` value to browsers.

2. Backend: `cd backend`, create and activate a virtual environment, then run `pip install -r requirements.txt` and `uvicorn app.main:app --reload`.

3. Frontend: `cd frontend`, run `npm install`, then `npm run dev`.

`CORS_ORIGINS` in `backend/.env` is a comma-separated allow-list. Add only the domains that should call your API. `VITE_API_URL` in `frontend/.env` points the browser app to the API; it is not a secret.

## GitHub upload checklist

- Commit source code, `requirements.txt`, and `package-lock.json`.
- Do not commit `.env`, `backend/uploads/`, `backend/models/`, virtual environments, `node_modules/`, or frontend build output; `.gitignore` already excludes them.
- If a real credential was ever committed or shared, revoke/rotate it before publishing. Removing it from a later commit does not remove it from Git history.

Upload a CSV, choose target/features/task/algorithm, train, then enter new values for prediction. APIs: `/api/upload`, `/api/dataset/{id}`, `/api/train`, `/api/model/{id}`, `/api/predict`, and `/api/health`.
