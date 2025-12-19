"""LangGraph nodes for RAG workflow

This module now performs a live web search at query time (SerpAPI if
configured, otherwise DuckDuckGo fallback) and merges those results with the
retrieved documents from the vector store. Uploaded/user documents are given
priority; web results are used to supplement and update answers.
"""

from src.state.rag_state import RAGState
from src.utils.web_search import search_web
from langchain_core.documents import Document


class RAGNodes:
    """Contains node functions for RAG workflow"""
    
    def __init__(self, retriever, llm):
        """
        Initialize RAG nodes
        
        Args:
            retriever: Document retriever instance
            llm: Language model instance
        """
        self.retriever = retriever
        self.llm = llm
    
    def retrieve_docs(self, state: RAGState) -> RAGState:
        """
        Retrieve relevant documents node
        
        Args:
            state: Current RAG state
            
        Returns:
            Updated RAG state with retrieved documents
        """
        docs = self.retriever.invoke(state.question)
        return RAGState(
            question=state.question,
            retrieved_docs=docs
        )
    
    def generate_answer(self, state: RAGState) -> RAGState:
        """
        Generate answer from retrieved documents node
        
        Args:
            state: Current RAG state with retrieved documents
            
        Returns:
            Updated RAG state with generated answer
        """
        # Perform a live web search to supplement retrieved documents. This
        # will run even if the user did not provide URLs. We limit to a few
        # top results to keep prompts short.
        web_docs: list[Document] = search_web(state.question, top_k=3)

        # Merge documents: prefer retrieved_docs (uploaded/user docs) first,
        # then append web search docs that aren't duplicates.
        merged_docs: list[Document] = []
        seen_sources = set()

        for doc in (state.retrieved_docs or []):
            src = (doc.metadata.get('source') if hasattr(doc, 'metadata') else None) or f'doc_{len(merged_docs)}'
            seen_sources.add(src)
            merged_docs.append(doc)

        for w in web_docs:
            src = w.metadata.get('source') if w.metadata else None
            if src and src in seen_sources:
                continue
            merged_docs.append(w)

        # Build a clear prompt that instructs the LLM to prefer user documents
        # and to cite web sources when used.
        context_parts = []
        for d in merged_docs:
            src = d.metadata.get('source') if d.metadata else 'unknown'
            header = f"[Source: {src}]"
            context_parts.append(header + "\n" + d.page_content[:4000])

        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""You are a helpful, expert assistant answering a user's question.

    Priority: First use the user-provided documents (these are the primary
    trusted sources). Supplement only where necessary with the web search results
    included below. Whenever you use web information, include the source URL in
    brackets immediately after the relevant statement.

    Context:
    {context}

    Question: {state.question}

    Answer format requirements (follow exactly):
    1) Short summary (one paragraph, 2-4 sentences) that directly answers the question.
    2) Detailed response as numbered or bulleted points covering reasoning, steps,
       evidence from the documents, and any caveats. Use sub-bullets when helpful.
    3) Practical example or short excerpt (if applicable) to illustrate key points.
    4) A final "Sources" section listing the URLs or document identifiers you used.

    Aim to be thorough and helpful (around 200-400 words). Prefer information from
    the uploaded/user documents; if you add web facts, explicitly cite their URLs.
    Do not hallucinate facts — if something is not found in the documents or web
    results, say "Not found in provided documents; web search shows ..." and cite
    the URL.
    """

        # Generate response using configured LLM
        response = self.llm.invoke(prompt)

        return RAGState(
            question=state.question,
            retrieved_docs=merged_docs,
            answer=response.content
        )