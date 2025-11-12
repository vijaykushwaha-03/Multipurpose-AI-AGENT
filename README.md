# AI-Agent

A simple command-line AI agent wired across three files, supporting OpenAI and Google Gemini:

- `config.py` loads API credentials and model settings (from environment or `.env`).
- `agent_pipeline.py` sends prompts to OpenAI or Google Gemini (auto-detected).
- `main.py` runs an interactive REPL loop.

## Setup

1) Python 3.9+ recommended.

2) Install dependencies:

```powershell
# From the project folder
your\python -m pip install -r requirements.txt
```

Replace `your\python` with your interpreter path. If using virtual environments, activate it first.

3) Provide configuration via environment variables or a `.env` file in the project root. Examples:

```dotenv
# OpenAI
API_KEY=sk-...your-openai-key...
MODEL_NAME=gpt-4o-mini
TEMPERATURE=0.7
# Optional: force provider (otherwise auto-detected)
# PROVIDER=openai
```

```dotenv
# Google Gemini
API_KEY=AIza...your-google-api-key...
MODEL_NAME=gemini-1.5-pro
TEMPERATURE=0.7
# Optional: force provider (otherwise auto-detected)
# PROVIDER=google
```

The app reads `.env` automatically.

## Run

```powershell
your\python .\main.py
```

Type your message and press Enter. Type `exit` to quit.

## Streamlit UI

You can run a simple web UI with Streamlit:

```powershell
your\python -m streamlit run .\app.py
```

Use the sidebar to switch provider (OpenAI/Gemini), set the model and temperature, and paste your API key.

## Notes
- Provider is auto-detected by `PROVIDER`, API key prefix, or model name:
	- `sk-...` or OpenAI model name → OpenAI
	- `AIza...` or `gemini-*` model name → Google Gemini
- The code attempts to use the modern OpenAI SDK (v1+). If a legacy version is installed, it falls back automatically.
- If you see a message about missing `API_KEY` or `MODEL_NAME`, ensure your environment variables or `.env` are set.
