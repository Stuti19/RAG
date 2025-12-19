"""Test script to verify the free RAG setup works"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

def test_groq_connection():
    """Test if Groq API is working"""
    try:
        from src.config.config import Config
        llm = Config.get_llm()
        response = llm.invoke("Hello! Just say 'Hi' back.")
        print(f"✅ Groq connection successful: {response.content}")
        return True
    except Exception as e:
        print(f"❌ Groq connection failed: {e}")
        print("Make sure you have a valid Groq API key:")
        print("1. Get free key: https://console.groq.com/keys")
        print("2. Add to .env: GROQ_API_KEY=\"your_key\"")
        return False

def test_embeddings():
    """Test if HuggingFace embeddings work"""
    try:
        from src.vectorstore.vectorstore import VectorStore
        vs = VectorStore()
        # Test embedding
        test_text = ["This is a test document"]
        embeddings = vs.embedding.embed_documents(test_text)
        print(f"✅ Embeddings working: {len(embeddings[0])} dimensions")
        return True
    except Exception as e:
        print(f"❌ Embeddings failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 Testing Free RAG Setup...")
    print("=" * 50)
    
    groq_ok = test_groq_connection()
    embeddings_ok = test_embeddings()
    
    print("=" * 50)
    if groq_ok and embeddings_ok:
        print("🎉 All tests passed! Your free RAG system is ready!")
        print("\nNext steps:")
        print("- Run: python main.py")
        print("- Or: streamlit run streamlit_app.py")
    else:
        print("❌ Some tests failed. Check the setup instructions.")

if __name__ == "__main__":
    main()