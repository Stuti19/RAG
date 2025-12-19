"""RAG Evaluation Module"""

import time
from typing import List, Dict, Any
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer
import numpy as np

class RAGEvaluator:
    """Comprehensive RAG evaluation system"""
    
    def __init__(self, llm):
        self.llm = llm
        self.similarity_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def evaluate_answer(self, question: str, answer: str, retrieved_docs: List[Document], 
                       ground_truth: str = None) -> Dict[str, Any]:
        """Complete RAG evaluation"""
        
        start_time = time.time()
        
        # Context preparation
        context = "\n".join([doc.page_content for doc in retrieved_docs])
        
        results = {
            "question": question,
            "answer": answer,
            "num_retrieved_docs": len(retrieved_docs),
            "context_length": len(context),
            "response_time": time.time() - start_time
        }
        
        # 1. Answer Relevance
        results["answer_relevance"] = self._evaluate_answer_relevance(question, answer)
        
        # 2. Context Relevance
        results["context_relevance"] = self._evaluate_context_relevance(question, retrieved_docs)
        
        # 3. Faithfulness
        results["faithfulness"] = self._evaluate_faithfulness(answer, context)
        
        # 4. Hallucination Detection
        results["hallucination_score"] = self._detect_hallucination(answer, context)
        
        # 5. Context Sufficiency
        results["context_sufficiency"] = self._evaluate_context_sufficiency(question, context)
        
        # 6. Semantic Similarity
        results["semantic_similarity"] = self._calculate_semantic_similarity(question, answer, context)
        
        # 7. Answer Accuracy (if ground truth provided)
        if ground_truth:
            results["answer_accuracy"] = self._evaluate_answer_accuracy(answer, ground_truth)
        
        return results
    
    def _evaluate_answer_relevance(self, question: str, answer: str) -> float:
        """Evaluate how relevant the answer is to the question"""
        prompt = f"""Rate the relevance of the answer to the question on a scale of 0-10.
        
Question: {question}
Answer: {answer}

Only respond with a number between 0-10."""
        
        try:
            response = self.llm.invoke(prompt)
            score = float(response.content.strip())
            return min(max(score, 0), 10) / 10  # Normalize to 0-1
        except:
            return 0.5  # Default score
    
    def _evaluate_context_relevance(self, question: str, retrieved_docs: List[Document]) -> float:
        """Evaluate relevance of retrieved documents"""
        if not retrieved_docs:
            return 0.0
        
        # Use semantic similarity between question and documents
        question_embedding = self.similarity_model.encode([question])
        doc_embeddings = self.similarity_model.encode([doc.page_content for doc in retrieved_docs])
        
        similarities = np.dot(question_embedding, doc_embeddings.T)[0]
        return float(np.mean(similarities))
    
    def _evaluate_faithfulness(self, answer: str, context: str) -> float:
        """Check if answer is faithful to context"""
        prompt = f"""Rate how faithful the answer is to the given context on a scale of 0-10.
A faithful answer only uses information from the context and doesn't add unsupported claims.

Context: {context[:1000]}...
Answer: {answer}

Only respond with a number between 0-10."""
        
        try:
            response = self.llm.invoke(prompt)
            score = float(response.content.strip())
            return min(max(score, 0), 10) / 10
        except:
            return 0.5
    
    def _detect_hallucination(self, answer: str, context: str) -> float:
        """Detect hallucinations in the answer"""
        prompt = f"""Rate the likelihood of hallucination in the answer on a scale of 0-10.
Hallucination means the answer contains information not supported by the context.

Context: {context[:1000]}...
Answer: {answer}

Rate 0 for no hallucination, 10 for high hallucination. Only respond with a number."""
        
        try:
            response = self.llm.invoke(prompt)
            score = float(response.content.strip())
            return min(max(score, 0), 10) / 10
        except:
            return 0.5
    
    def _evaluate_context_sufficiency(self, question: str, context: str) -> float:
        """Check if context has sufficient information to answer"""
        prompt = f"""Rate how sufficient the context is to answer the question on a scale of 0-10.

Question: {question}
Context: {context[:1000]}...

Only respond with a number between 0-10."""
        
        try:
            response = self.llm.invoke(prompt)
            score = float(response.content.strip())
            return min(max(score, 0), 10) / 10
        except:
            return 0.5
    
    def _calculate_semantic_similarity(self, question: str, answer: str, context: str) -> Dict[str, float]:
        """Calculate semantic similarities"""
        embeddings = self.similarity_model.encode([question, answer, context])
        
        return {
            "question_answer_similarity": float(np.dot(embeddings[0], embeddings[1])),
            "question_context_similarity": float(np.dot(embeddings[0], embeddings[2])),
            "answer_context_similarity": float(np.dot(embeddings[1], embeddings[2]))
        }
    
    def _evaluate_answer_accuracy(self, answer: str, ground_truth: str) -> float:
        """Compare answer with ground truth"""
        prompt = f"""Rate how accurate the answer is compared to the ground truth on a scale of 0-10.

Ground Truth: {ground_truth}
Generated Answer: {answer}

Only respond with a number between 0-10."""
        
        try:
            response = self.llm.invoke(prompt)
            score = float(response.content.strip())
            return min(max(score, 0), 10) / 10
        except:
            return 0.5
    
    def print_evaluation_report(self, results: Dict[str, Any]):
        """Print formatted evaluation report"""
        print("\n" + "="*60)
        print("📊 RAG EVALUATION REPORT")
        print("="*60)
        
        print(f"❓ Question: {results['question']}")
        print(f"💬 Answer: {results['answer'][:100]}...")
        print(f"📄 Retrieved Docs: {results['num_retrieved_docs']}")
        print(f"⏱️  Response Time: {results['response_time']:.2f}s")
        
        print("\n📈 QUALITY METRICS:")
        print(f"  Answer Relevance:     {results['answer_relevance']:.2f}/1.0")
        print(f"  Context Relevance:    {results['context_relevance']:.2f}/1.0")
        print(f"  Faithfulness:         {results['faithfulness']:.2f}/1.0")
        print(f"  Context Sufficiency:  {results['context_sufficiency']:.2f}/1.0")
        print(f"  Hallucination Risk:   {results['hallucination_score']:.2f}/1.0")
        
        if 'answer_accuracy' in results:
            print(f"  Answer Accuracy:      {results['answer_accuracy']:.2f}/1.0")
        
        print("\n🔗 SEMANTIC SIMILARITIES:")
        sim = results['semantic_similarity']
        print(f"  Question ↔ Answer:    {sim['question_answer_similarity']:.2f}")
        print(f"  Question ↔ Context:   {sim['question_context_similarity']:.2f}")
        print(f"  Answer ↔ Context:     {sim['answer_context_similarity']:.2f}")
        
        # Overall score
        core_metrics = [
            results['answer_relevance'],
            results['context_relevance'], 
            results['faithfulness'],
            results['context_sufficiency']
        ]
        overall_score = np.mean(core_metrics) - (results['hallucination_score'] * 0.2)
        print(f"\n🎯 OVERALL SCORE: {max(overall_score, 0):.2f}/1.0")
        print("="*60)