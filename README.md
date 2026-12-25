# Wine quality predictor

Extract the ZIP and open the wine-quality-predictor folder in VS Code.
Open Terminal > New Terminal and run these PowerShell commands from the folder containing app.py:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

Open the Local URL printed in the terminal (usually http://localhost:8501).
Select red or white wine, enter measured values, and click Check wine quality.
Press Ctrl+C to stop the server.

The first prediction for each wine type trains a regularized linear regression model using the included CSV data.
Predictions estimate sensory quality and do not establish food safety.

