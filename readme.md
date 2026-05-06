Here's everything — open 4 separate Anaconda Prompt windows:

**Window 1 — MLflow:**
```
conda activate ner_env
cd G:\multi_domain_ner
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root ./mlruns/artifacts
```

**Window 2 — FastAPI:**
```
conda activate ner_env
cd G:\multi_domain_ner\backend\app
uvicorn main:app --reload --host 127.0.0.1 --port 8001
```

**Window 3 — Next.js:**
```
conda activate ner_env
cd G:\multi_domain_ner\frontend\ner-ui
npm run dev
```

**Window 4 — Jupyter:**
```
conda activate ner_env
cd G:\multi_domain_ner
jupyter notebook
```

**All services running at:**
```
MLflow    → http://127.0.0.1:5000
FastAPI   → http://127.0.0.1:8001
API Docs  → http://127.0.0.1:8001/docs
Next.js   → http://localhost:3000
Jupyter   → http://localhost:8888
```

Send a screenshot when all 4 are running and we fix Bug 2 — the React UI colors.