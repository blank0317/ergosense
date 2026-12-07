# ErgoSense Python application

## Run locally
Use Python 3.10 or 3.11 for best MediaPipe compatibility.

Windows:
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy publicly
Upload `app.py`, `requirements.txt`, and `.streamlit/config.toml` to a GitHub repository. Then connect the repository at https://share.streamlit.io/, choose branch `main`, and set main file path to `app.py`.

## Important
RULA/REBA values in this prototype are simplified screening estimates, not official validated scoring algorithms. Hosted SQLite history is not guaranteed to persist across restarts and is not shared private per-user storage.
