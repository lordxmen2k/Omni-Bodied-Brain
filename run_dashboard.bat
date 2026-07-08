@echo off
cd /d "G:\AI_Research_Only\Robot Brain\omnibrain"
python -m uvicorn omnibrain.dashboard.app:app --host 127.0.0.1 --port 8000 >> "G:\AI_Research_Only\Robot Brain\omnibrain\logs\dashboard_combined.log" 2>&1