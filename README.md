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

## Important notes
- This is a Phase 1 prototype, not a structural-engineering decision system.
- Priority values are manually selected. The application does not calculate structural risk automatically.
- Only enter interventions approved by your conservation authority or project team.
- For a real multi-user deployment, add authentication, role permissions, CSRF protection,
  database transactions/backups, and a production WSGI server. Do not deploy Flask's debug
  server publicly.
- Change `app.secret_key` before any deployment.
