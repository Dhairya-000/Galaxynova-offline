@echo off
echo Starting Galaxy Nova AI (Offline Mode)...
pip install -r requirements.txt
start http://localhost:8000
python server.py
pause
