Extract the entire folder to Desktop. Keep app.py and data together.
In Thonny Shell (>>>):
import sys, subprocess
subprocess.Popen([sys.executable, '-m', 'pip', 'install', 'pandas', 'plotly'], creationflags=subprocess.CREATE_NEW_CONSOLE)
After installation finishes:
subprocess.Popen([sys.executable, '-m', 'streamlit', 'run', r'C:\Users\YuShan\Desktop\Ames_Dashboard\app.py', '--server.port=8504', '--server.headless=true'], creationflags=subprocess.CREATE_NEW_CONSOLE)
Open http://localhost:8504. Adjust path if needed.
Sources: uploaded Dec 4 UTC Task A/B/C archives; Task A saved Ademo2 figures, Task B CSVs, Task C Final Task_C_outputs. No model retraining. No holdout results shown.
