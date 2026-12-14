# MediMind AI prescription service

Flask API for clinician-reviewed prescription drafts. It retrieves relevant passages from the medical PDF reference collection in `data/` using sentence-transformer embeddings and Pinecone, then asks Groq for a structured response.

## Setup

Use Python 3.10 or newer. Create a virtual environment, install dependencies, and configure credentials:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` and `PINECONE_API_KEY` in `.env`. The default index is `medical-chatbot`, with 384 dimensions and cosine distance. Use the same Pinecone index for retrieval and indexing. Optional index name, cloud and region settings are in `.env.example`.

Build or refresh the index once after changing PDFs:

```bash
python store_index.py
```

The embedding model downloads on first run. Start the API:

```bash
python app.py
```

The service listens on port 5000 by default (`PORT` can override it). `GET /health` checks process availability. `POST /generate_prescription` expects `name`, `age`, `gender`, `allergies`, `medical_history`, and `symptoms`; it returns `diagnosis`, `notes`, and `prescription_items` at the top level, matching the MediMind frontend response contract.

Each medication item contains `medicine`, `dosage` (dose, route, frequency, and duration where supported), and `instructions`. When retrieved references and patient details do not support a safe medication suggestion, the service returns an empty medication list and explains the missing information. Generated drafts require review and approval by a licensed clinician before use.
