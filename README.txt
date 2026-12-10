# University Campus Digital Twin

## Requirements
- Windows 10/11
- Python 3.10 or newer
- VS Code (recommended)

## Run on Windows
1. Extract this ZIP.
2. Open the extracted `campus_digital_twin` folder in VS Code.
3. Open Terminal > New Terminal.
4. Create a virtual environment:
   `python -m venv venv`
5. Activate it in PowerShell:
   `venv\Scripts\Activate`
   If PowerShell blocks activation, run:
   `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
   then activate again.
6. Install libraries:
   `python -m pip install -r requirements.txt`
7. Start the website:
   `python app.py`
8. Open Chrome and visit:
   `http://127.0.0.1:5000`

## Pages
- `/` dashboard
- `/whatif` scenario simulator
- `/reports` model metrics and CSV download
- `/download` download historical CSV

## How the ML works
The app creates a reproducible demonstration dataset with 180 days of hourly records. A RandomForestRegressor learns campus activity from hour, weekday, exam-period and event-day indicators. The model output is used to estimate classroom, library, transport and energy demand.

## Important
This prototype uses synthetic sample data. Dashboard values are not live LPU data or actual sensor readings. For a real deployment, connect approved historical records or IoT sensors and retrain the model.
