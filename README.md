# 📊 Tablyze

Tablyze is an AI-powered data analysis tool that lets you upload CSV files or PDFs, instantly visualize key statistics, and generate human-readable insights using AI.

Built with **Next.js**, **FastAPI**, **Pandas**, **Plotly**, and **Groq AI**.

---

## ✨ Features

- 📂 Upload CSV and PDF files
- 📄 Extract tables and searchable text from PDFs
- 📈 Interactive dashboard
- 📊 Summary statistics
- 🔍 Missing value analysis
- 📉 Correlation heatmap
- 📦 Data type detection
- 🤖 Conversational AI Data Agent for dataset questions and evidence-backed follow-ups
- ⚡ Fast API backend
- 🎨 Modern responsive UI

---

## 🛠️ Tech Stack

### Frontend
- Next.js
- React
- TypeScript
- Tailwind CSS
- Recharts

### Backend
- FastAPI
- Pandas
- NumPy
- PyMuPDF and pdfplumber
- Uvicorn

### AI
- Groq API
- Llama 3

---

## 📸 Screenshots

> upcoming...

```
/screenshots
    dashboard.png
    upload.png
    summary.png
```

---

## 🚀 Getting Started

### Clone the repository

```bash
git clone https://github.com/yourusername/tablyze.git
cd tablyze
```

---

## Backend Setup

```bash
cd backend

python -m venv venv

# Windows
venv\Scripts\activate

pip install -r requirements.txt

uvicorn main:app --reload
```

Backend runs on:

```
http://localhost:8000
```

---

## Frontend Setup

```bash
cd frontend

npm install
npm run dev
```

Frontend runs on:

```
http://localhost:3000
```

---

## Environment Variables

Create a `.env` file inside the backend folder (see `backend/.env.example`).

```env
GROQ_API_KEY=your_api_key_here
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SECRET_KEY=your-supabase-secret-key
SUPABASE_STORAGE_BUCKET=bucket1
```

### Supabase persistence

The upload endpoint stores each uploaded CSV or PDF and a complete analysis PDF in the private Supabase Storage bucket `bucket1`, alongside the analysis record in the `dataset_analyses` Postgres table. The dashboard provides a temporary signed link to download the stored analysis PDF.

1. Create a Supabase project.
2. Run the complete [`supabase/schema.sql`](./supabase/schema.sql) in the SQL Editor for that same project. It creates the `public.dataset_analyses` table and `bucket1`, grants the backend service role the required table access, and requests a PostgREST schema-cache reload.
3. Add `SUPABASE_URL`, `SUPABASE_SECRET_KEY`, and optionally `SUPABASE_STORAGE_BUCKET` to `backend/.env` (locally) and the backend deployment environment. Find the project URL and secret key in your Supabase project's API settings. The bucket setting defaults to `bucket1`.
4. Restart/redeploy the backend.

Keep the secret key server-side and never expose it in browser code. Row-level security is enabled with no client access policies, and the storage bucket is private. The saved analysis PDF download link expires after seven days. This app currently has no sign-in, so saved records are not associated with individual users and there is no user-facing history/retrieval page. Each successful upload stores the original file, the analysis PDF, and one analysis record. Uploads return an explicit error if Supabase is not configured or persistence fails.

### PDF table extraction

The backend uses PyMuPDF and pdfplumber to read selectable PDF text and tables. PDFs must contain at least one usable table, and extracted tables must share a consistent column layout; text-only or scanned PDFs are rejected. Compatible tables are combined and analyzed by the same Pandas pipeline as CSV data, and the dashboard previews the extracted records. Searchable PDF text is also available to the Data Agent.

---

## Project Structure

```
tablyze/
│
├── frontend/
│   ├── app/
│   │   ├── api/
│   │   ├── components/
│   │   ├── globals.css
│   │   ├── layout.tsx
│   │   └── page.tsx
│   ├── public/
│   ├── package.json
│   ├── tsconfig.json
│   └── next.config.ts
│
├── backend/
│   ├── agent/
│   ├── tests/
│   ├── main.py
│   ├── analysis.py
│   ├── pdf_processing.py
│   ├── cache.py
│   ├── persistence.py
│   ├── reporting.py
│   ├── requirements.txt
│   ├── .env.example
│   ├── pyproject.toml
│   └── .env
│
├── sample.csv
├── LICENSE
└── README.md
```

---

## How It Works

1. Upload a CSV or PDF file.
2. FastAPI parses CSV data or extracts structurally consistent tables and searchable text from PDFs.
3. FastAPI processes the extracted dataset using Pandas.
4. Statistical summaries are generated.
5. Correlations and missing values are computed.
6. The Data Agent can answer follow-up questions using recent conversation context to resolve references; findings remain grounded in current table analysis or extracted PDF text.
7. Results are displayed in an interactive dashboard.

---

## Example AI Input

```json
{
  "rows": 891,
  "columns": 12,
  "missing": {
    "Age": 177,
    "Cabin": 687
  },
  "correlations": {
    "Fare-Pclass": -0.55
  }
}
```

---

## Future Improvements

- Export reports as PDF
- More visualization types
- Multiple dataset comparison
- User authentication
- Drag-and-drop upload
- AI recommendations for preprocessing

---

## Contributing

Contributions are welcome!

1. Fork the repository
2. Create a feature branch
3. Commit your changes
4. Open a Pull Request

---

## License

This project is licensed under the MIT License.

---

## Author

**Shruti Bhute**

If you found this project useful, consider giving it a ⭐ on GitHub.
