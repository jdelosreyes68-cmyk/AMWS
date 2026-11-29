# AMWS Conservation Analytics Dashboard

Modular Streamlit dashboard for survey analytics on conservation behavior near Agusan Marsh Wildlife Sanctuary.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Upload the survey workbook or CSV using the sidebar. Analytical pages are separated under `views/`; shared data/scoring helpers are under `utils/`.
