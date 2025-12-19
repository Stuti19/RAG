"""Test RAG with local files in data folder"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder

def main():
    """Test RAG with local files"""
    
    print("🔍 Testing RAG with Local Files...")
    
    # Initialize components
    llm = Config.get_llm()
    doc_processor = DocumentProcessor(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
        llm=llm
    )
    vector_store = VectorStore()
    
    # Process documents (will load from data folder + URLs)
    print("\n📄 Loading documents...")
    documents = doc_processor.process_urls(Config.DEFAULT_URLS)
    print(f"✅ Loaded {len(documents)} document chunks")
    
    # Create vector store
    print("\n🔍 Creating vector store...")
    vector_store.create_vectorstore(documents)
    
    # Build graph
    print("\n🔗 Building RAG graph...")
    graph_builder = GraphBuilder(
        retriever=vector_store.get_retriever(),
        llm=llm
    )
    graph_builder.build()
    
    print("\n✅ RAG system ready!")
    
    # Test questions
    test_questions = [
        "What is attention mechanism?",  # Should work with your PDF
        "What are the key components of LLM-powered agents?",  # From URLs
    ]
    
    for question in test_questions:
        print(f"\n❓ Question: {question}")
        result = graph_builder.run(question)
        print(f"💬 Answer: {result['answer']}")
        print(f"📄 Used {len(result['retrieved_docs'])} documents")
        print("-" * 50)

if __name__ == "__main__":
    main()