# Marsh Warden

Wetland information and conservation policy assistant for Sri Lanka.

## Current Backend Behavior

- Uses one `GOOGLE_API_KEY`
- No API key rotator
- Allows up to `30` concurrent requests by default
- Returns `503 Server is busy` when all request slots are occupied for too long
- Retries transient Gemini failures with backoff
- Keeps each request's chat history isolated to avoid cross-user answer leakage

## Backend Environment

Create `backend/.env` with:

```dotenv
GOOGLE_API_KEY=AIzaSy...your-single-key
GEMINI_MODEL_NAME=gemma-3-12b-it
MAX_CONCURRENT_REQUESTS=30
REQUEST_SLOT_TIMEOUT_SECONDS=20

GOOGLE_CLIENT_ID=...
GOOGLE_CLIENT_SECRET=...
GOOGLE_REDIRECT_URI=http://localhost:5173/auth/callback

INDEX_FILE_1=pdf_index_enhanced1.pkl
INDEX_FILE_2=pdf_index_enhanced2.pkl
INDEX_FILE_3=pdf_index_enhanced3.pkl
PDF_FOLDER=./pdfs
```

## Run

Backend:

```bash
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Frontend:

```bash
cd frontend
npm install
npm run dev
```

## Notes

- One API key cannot bypass Gemini provider quota limits.
- The app now handles overload more safely, but if `429` errors continue under real traffic, reduce concurrency or increase provider quota.
"# REACT-IWMI-MARSH-WARDEN" 
