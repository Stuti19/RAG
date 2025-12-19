"""RAG Evaluation Script"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder
from src.evaluation.rag_evaluator import RAGEvaluator

def main():
    """Run RAG evaluation"""
    
    print("🔍 Initializing RAG System for Evaluation...")
    
    # Initialize components
    llm = Config.get_llm()
    doc_processor = DocumentProcessor(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
        llm=llm
    )
    vector_store = VectorStore()
    
    # Process documents
    documents = doc_processor.process_urls(Config.DEFAULT_URLS)
    vector_store.create_vectorstore(documents)
    
    # Build graph
    graph_builder = GraphBuilder(
        retriever=vector_store.get_retriever(),
        llm=llm
    )
    graph_builder.build()
    
    # Initialize evaluator
    evaluator = RAGEvaluator(llm)
    
    # Test questions
    test_questions = [
        "What is the concept of agent loop in autonomous agents?",
        "What are the key components of LLM-powered agents?",
        "Explain the concept of diffusion models for video generation."
    ]
    
    print("\n🧪 Running Evaluation Tests...")
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*20} TEST {i} {'='*20}")
        
        # Get RAG response
        result = graph_builder.run(question)
        
        # Evaluate
        eval_results = evaluator.evaluate_answer(
            question=question,
            answer=result['answer'],
            retrieved_docs=result['retrieved_docs']
        )
        
        # Print report
        evaluator.print_evaluation_report(eval_results)

if __name__ == "__main__":
    main()