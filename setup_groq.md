# Groq Setup Instructions (Free & High Accuracy)

## 1. Get Free Groq API Key

1. Go to: https://console.groq.com/keys
2. Sign up with Google/GitHub (free)
3. Click "Create API Key"
4. Copy your API key

## 2. Add API Key to .env

Open `.env` file and replace:
```
GROQ_API_KEY="your_actual_api_key_here"
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## 4. Run Your RAG System

```bash
python main.py
```

Or for Streamlit UI:
```bash
streamlit run streamlit_app.py
```

## Why Groq?

✅ **Free Tier**: 14,400 requests/day  
✅ **High Accuracy**: Llama 3.1 70B model  
✅ **Fast**: Optimized inference  
✅ **No Installation**: Cloud-based  

## Available Models

- `llama-3.1-70b-versatile` (recommended, highest accuracy)
- `llama-3.1-8b-instant` (faster, good accuracy)
- `mixtral-8x7b-32768` (alternative option)

To change model, update `LLM_MODEL` in `src/config/config.py`