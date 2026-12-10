# Heritage Conservation Assistant — Phase 1

A starter Flask application for recording heritage buildings, zones, structural defects,
inspections, approved interventions, defect priorities, and priority-change history.

## Requirements
- Python 3.9+
- pip

## Run on Windows
1. Extract the ZIP file.
2. Open Command Prompt or PowerShell in the extracted `heritage_conservation_phase1` folder.
3. Create and activate a virtual environment (recommended):

   ```powershell
   py -m venv venv
   .\venv\Scripts\activate
   ```

4. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

5. Start the application:

   ```powershell
   python app.py
   ```

6. Open http://127.0.0.1:5000 in your browser.

## Run on macOS / Linux
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python app.py
```

## How to test the workflow
1. Register a building.
2. Open the building and add zones such as North wall, Main entrance, and Roof.
3. Record an inspection.
4. Add defects under the relevant zones.
5. Add approved interventions in the Interventions section.
6. Return to the building record and map interventions to defects.
7. Change a defect priority and provide a reason. Open its history to see the old priority, new priority, date, user, and rationale.

## Data storage
The application stores records in JSON files in the `data/` directory. Keep backups of this folder.

## RAG demo knowledge
The synthetic source corpus is `data/rag_documents.json`; it labels each entry with its
source, source files, building ID, and demo status. The generated ChromaDB index is stored
in `data/chroma/`. Commit the index with the corpus to make the demo knowledge available
from a GitHub checkout.
All example content is fictional and is not verified heritage research, a site survey, or
engineering advice.

Rebuild the index after changing the corpus:

```bash
python rag_index.py
```

The builder uses batches of 32 documents and stable IDs, so rerunning it updates the same
records instead of adding duplicates. Building, zone, and defect records are also
automatically indexed when saved and synchronized when building chat searches. These
application records are not automatically verified or labelled as synthetic. The index
is Git-tracked: use demo or explicitly authorized data only, and review it before
committing or pushing. Existing records are indexed on the next search.

Commit corpus and index changes together. The index is a single-user demo seed, not a
multi-user database. ChromaDB may modify its
database and vector-index files even during queries, leaving Git-tracked files changed.
Review index changes before committing; do not run concurrent rebuilds and chats.
Chat history is not written into the index. Do not put personal information, credentials,
or unauthorized records in the application or its index.

Indexing and querying use ChromaDB's `DefaultEmbeddingFunction` with the local
`all-MiniLM-L6-v2` model. ChromaDB 1.5.9 and Google GenAI 1.47.0 are pinned in
`requirements.txt`. On first use, Chroma downloads the model files (about 79 MB) and
caches them under `~/.cache/chroma/onnx_models/`; this requires network access. The same
pinned ChromaDB default embedding implementation must be used when rebuilding and querying
the index. Model download or embedding errors should be resolved rather than switching
silently to another model.

Retrieval accepts results with a Chroma cosine distance no greater than `0.80`; if no
building-scoped passage meets that cutoff, it is excluded. For zone questions, the
selected building's application-record summary is also supplied by exact building ID,
even when its vector distance is weak. The assistant must say when the records do not
answer a question.

Building or querying the local vector index does not require Gemini credentials. Gemini
response generation requires `GEMINI_API_KEY`; `GEMINI_MODEL` optionally selects the
generation model and defaults to `gemini-3.5-flash-lite`. Keep credentials in the local
environment or an ignored `.env` file, never in the corpus or committed index.

To start Building RAG, run the Flask application as usual, select **Building RAG**
from the navigation (or **Ask Building RAG about this building** from a building record), choose a
registered building, and send a question. The chat shows passage and structured-record
source IDs and flags synthetic demo information; catalogue examples are not approval to
perform repairs. If citations are missing or invalid, the app makes one additional Gemini
request with tools disabled; it reports failure if the corrected citations are still
invalid. ID checks do not prove that a cited source supports every claim, so review
answers against the records. Changing buildings starts a separate conversation context.

For the earlier synthetic-only scenario results, retrieval measurements, reproducibility steps and architecture
diagram, see [evaluation/REPORT.md](evaluation/REPORT.md).

## Important notes
- This is a Phase 1 prototype, not a structural-engineering decision system.
- Priority values are manually selected. The application does not calculate structural risk automatically.
- Only enter interventions approved by your conservation authority or project team.
- For a real multi-user deployment, add authentication, role permissions, CSRF protection,
  database transactions/backups, and a production WSGI server. Do not deploy Flask's debug
  server publicly.
- Change `app.secret_key` before any deployment.
