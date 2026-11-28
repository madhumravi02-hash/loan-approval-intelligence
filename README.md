# Loan Approval Intelligence

An educational end-to-end project: inspect and prepare loan data, compare and tune classifiers, optionally train an ANN, explain verified predictions with an optional GenAI layer, and serve estimates through FastAPI and Streamlit. This is not a lending decision service.

## Quick start

Use Python 3.11 (recommended; TensorFlow is supported on Python 3.11–3.13). Create a virtual environment and install dependencies, including TensorFlow for the optional ANN:

```powershell
pip install -r requirements.txt
python -m src.data
python -m src.analysis
python -m src.train
uvicorn api.main:app --reload
```

The repository includes a synthetic demonstration CSV. To create demo data only when the raw data file does not exist, run `python -m src.data --make-demo`. This command refuses to overwrite an existing file; `--force-demo` is an explicit destructive override. For a real dataset, place the authorized CSV at `data/raw/loan_applications.csv` or pass `--input PATH` and run only `python -m src.data`.

Open `http://localhost:8000/docs`; in another terminal run `streamlit run app/streamlit_app.py`.

The default dataset is synthetic, generated to make the workflow runnable. For your submission, add a real educational dataset to `data/raw/`, then record its exact URL, version, license, and attribution here. No actual dataset was attached. Demo generated labels have no relationship to real lending criteria.

## Dataset record

- Source: synthetic demo data by default; replace with your chosen dataset.
- Synthetic demo source/version/license: see `data/README.md`; if replacing it with a real dataset, record exact URL, version, license, and attribution here before submission.
- Target: `Loan_Status` (`Y` approved, `N` rejected).

## Project journey

The four levels and seven notebooks remain intact:

1. **Foundations:** data understanding, cleaning, EDA, statistics, and preprocessing (`01`–`05`).
2. **Core ML:** model comparison, CV, tuning, and final pipeline (`06`).
3. **Deep Learning & GenAI:** optional ANN comparison and responsible explanation layer (`07`).
4. **AI Solution:** FastAPI, Streamlit, Docker, and optional Render deployment.

- Foundations: `src/data.py` cleans known categories and numeric fields, removes exact duplicates, engineers `TotalIncome`, preserves extremes pending investigation, and writes data quality and descriptive summaries. `Gender` is retained for subgroup audit only and excluded from predictors. It does not train a model.
- EDA and statistics: `python -m src.analysis` writes outcome/group plots and a documented Welch t-test for mean applicant income.
- Core ML: `src/train.py` compares logistic regression, decision tree, random forest, and gradient boosting; tunes logistic regression and random forest by stratified cross-validation; fits imputation, encoding, scaling, and model together to prevent leakage; selects across baseline and tuned candidates by training CV F1 and reports holdout accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and a limited gender subgroup audit.
- ANN: `python -m src.ann` runs an optional Keras experiment after `pip install tensorflow`, and saves its model plus preprocessing transformers.
- GenAI: Streamlit can optionally explain verified output via OpenAI Responses API. The language model gets only model output and global feature ranking, never applicant fields, and cannot set the numeric result.
- Solution: FastAPI `/predict`, Streamlit UI, Docker Compose.

Seven guide-aligned notebooks are in `notebooks/`. Add dataset-specific narrative and interpret findings from your chosen dataset; do not submit synthetic-demo results as real evidence.

## Security

`.env` is ignored by Git and excluded from Docker builds. The optional OpenAI explanation is disabled unless `ENABLE_OPENAI_EXPLANATIONS=true` is set explicitly. Never paste keys into chat or commit them. The app works without a key; Docker Compose does not pass a key from `.env` into the container.

## Responsible use

Synthetic demo data is small and unrepresentative. Real historical approval data can encode unfairness and omit important context. Examine provenance, leakage, calibration and subgroup performance. Keep a qualified human decision-maker involved; model estimates are not guarantees, credit decisions, or reasons to deny credit.

## Docker

After training the model, `docker compose up --build` runs API on port 8000 and UI on port 8501. Compose mounts `models/` read-only from the local project. Visit `http://localhost:8501`; API docs are at `http://localhost:8000/docs`. If the model is missing, startup stops with instructions; it never replaces a dataset automatically. Set `ALLOW_SYNTHETIC_DEMO=true` only to explicitly build a synthetic model.

## Offline integration checks

Run `pytest` from the project root with `PYTHON_DOTENV_DISABLED=1`, `OPENAI_API_KEY` empty, and `ENABLE_OPENAI_EXPLANATIONS=false`. The integration checks exercise API prediction and the Streamlit entry point without loading `.env` or making OpenAI requests.

## Cloud deployment (Render blueprint)

`render.yaml` defines two free demo web services in Singapore. During Blueprint setup, Render prompts for `ALLOW_SYNTHETIC_DEMO`; choose `true` only when you want the explicitly synthetic demo. If false and no trained model exists, API startup stops with instructions. It does not silently replace a missing dataset. For real data, package and configure your model/data securely yourself; local data and model artifacts are excluded from Docker builds. The Streamlit service connects to the API over Render's private service network. Add `OPENAI_API_KEY` to the UI service's environment only if you intentionally enable GenAI explanations; never put it in `render.yaml` or Git. These public demo endpoints have no authentication and must not receive real applicant data. For real datasets, configure privacy, authentication, access controls, and compute before deployment. See Render's [Blueprint reference](https://render.com/docs/blueprint-spec) and [Docker service docs](https://render.com/docs/docker).

The Docker build excludes `.env`, local datasets, trained models, and generated reports. This prevents local secrets or applicant data from being sent to the cloud build.
