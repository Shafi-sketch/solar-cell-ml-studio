# Solar Cell ML Prototype (Streamlit Web App)

An interactive machine learning web application for predicting **Perovskite Solar Cell Power Conversion Efficiency (PCE)** and full **J-V parameters (`Voc`, `Jsc`, `FF`, `PCE`)**, complete with **95% prediction intervals**, **Isolation Forest anomaly detection**, and **PCA + K-Means composition clustering**.

## Project Files

- `Solar Cell data set.csv` — Experimental perovskite solar cell dataset (42,443 records).
- `ml_utils.py` — Shared feature engineering and chemical formula parser (`parse_chemical_formula`).
- `train_model.py` — Offline training script that generates compressed model artifacts in `./artifacts/`.
- `app.py` — Streamlit web application connected to the trained ML models.
- `requirements.txt` — Python dependencies for local runs and cloud deployment.

## Run Locally in VS Code

1. Open `e:\ML ESE` in VS Code and open a PowerShell terminal.
2. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. (If you haven't generated `artifacts/` yet) train the models:
   ```powershell
   python train_model.py
   ```
4. Launch the web interface:
   ```powershell
   streamlit run app.py
   ```

## Free Deployment (Streamlit Community Cloud)

1. Push `app.py`, `ml_utils.py`, `train_model.py`, `requirements.txt`, `.streamlit/config.toml`, and `artifacts/` to a public GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with GitHub.
3. Click **Create app**, select your repository and `app.py`, and click **Deploy**.
