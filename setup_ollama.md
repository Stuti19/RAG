# Ollama Setup Instructions

## 1. Install Ollama

### Windows:
1. Download Ollama from: https://ollama.ai/download
2. Run the installer
3. Ollama will start automatically

### Alternative (if above doesn't work):
```bash
# Using PowerShell
iwr -useb https://ollama.ai/install.ps1 | iex
```

## 2. Download the Model

Open Command Prompt or PowerShell and run:
```bash
ollama pull llama3.2
```

This will download the Llama 3.2 model (about 2GB).

## 3. Verify Installation

Check if Ollama is running:
```bash
ollama list
```

You should see `llama3.2` in the list.

## 4. Test the Model

```bash
ollama run llama3.2
```

Type a test message and press Enter. Type `/bye` to exit.

## 5. Install Python Dependencies

```bash
pip install -r requirements.txt
```

## 6. Run Your RAG System

```bash
python main.py
```

Or for the Streamlit UI:
```bash
streamlit run streamlit_app.py
```

## Troubleshooting

- If Ollama isn't running, start it manually: `ollama serve`
- Default Ollama URL: http://localhost:11434
- To use a different model, change `LLM_MODEL` in `src/config/config.py`

## Available Free Models

- `llama3.2` (recommended, 2GB)
- `llama3.2:1b` (smaller, 1GB)
- `phi3` (Microsoft, 2GB)
- `gemma2:2b` (Google, 1.6GB)

To switch models:
1. Download: `ollama pull <model-name>`
2. Update `LLM_MODEL` in config.py