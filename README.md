# Kaplan-Meier Curve Log-Rank Tool

This Streamlit website uploads a Kaplan-Meier curve image, uses an LLM vision API to estimate event and censoring observations, and computes a log-rank test from the extracted table.

The hosted page opens with cached biomedical extraction data, so reviewers can use the website without an API key. The page uses a blue and pink theme and has an extra-credit tab for indirect A vs C comparisons from two biomedical articles with a shared comparator.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## API Key

Create a local `.env` file if you want to call the API:

```text
OPENAI_API_KEY=your_real_key_here
OPENAI_MODEL=gpt-4.1-mini
```

Do not submit `.env` or any real API keys. Submit `.env.example`, cached runs, and screenshots instead.

The extraction code uses the OpenAI Responses API with Pydantic structured outputs, matching the official Structured Outputs pattern: https://platform.openai.com/docs/guides/structured-outputs?api-mode=responses&lang=python

## PyCharm Steps

1. Open PyCharm.
2. Choose `File` -> `Open` and select this folder: `/Users/lizhuoqing/Documents/New project`.
3. Open the PyCharm terminal at the bottom of the window.
4. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

5. Install the packages:

```bash
pip install -r requirements.txt
```

6. If you want real LLM extraction, create a file named `.env` in the project root:

```text
OPENAI_API_KEY=your_real_key_here
OPENAI_MODEL=gpt-4.1-mini
```

7. Run the website from the PyCharm terminal:

```bash
streamlit run app.py
```

8. Open the browser link shown by Streamlit, usually `http://localhost:8501`.

## Cached Runs

The app starts with cached demo mode turned on and provides three cached runs in `examples/cached_runs/`. Each run includes:

- a cached Kaplan-Meier curve image
- extracted event/censor rows
- treatment group names
- notes explaining that the rows are approximate pseudo-observations

## Railway Deployment

This project is ready to deploy on Railway with cached outputs only.

1. Push this project to a GitHub repository. Do not push `.env`, `.venv`, `.idea`, or `__pycache__`.
2. Go to Railway and choose `New Project`.
3. Choose `Deploy from GitHub repo`.
4. Select this repository.
5. Railway should detect Python automatically.
6. The included `Procfile` starts the website with Streamlit on Railway's assigned port.
7. After deployment finishes, open the generated Railway domain and submit that link.

No Railway environment variables are required for cached demo mode. Add `OPENAI_API_KEY` only if you want live LLM extraction on the hosted site.

## Files

- `app.py`: Streamlit website and user interface
- `llm_extract.py`: LLM vision extraction code
- `stats.py`: log-rank and indirect comparison statistics
- `examples/cached_runs/`: three cached KM curve runs for hosted demos
- `requirements.txt`: Python packages
- `.env.example`: template for your local API key file

## Extra Credit Article Example

The indirect comparison tab includes a real biomedical example:

- A vs B: trastuzumab deruxtecan vs trastuzumab emtansine in DESTINY-Breast03.
- B vs C: trastuzumab emtansine vs lapatinib plus capecitabine in EMILIA.
- A vs C estimate: add `log(HR A vs B)` plus `log(HR B vs C)`, then combine standard errors using `sqrt(SE_AB^2 + SE_BC^2)`.

This is a teaching example. A real network meta-analysis needs compatible populations, endpoints, follow-up, and assumptions.

## Notes

Kaplan-Meier curve reconstruction from an image is approximate. The app shows the extracted table so the user can inspect and edit observations before computing the log-rank test.
