"""Streamlit UI for Agentic RAG System with File Upload"""

import streamlit as st
from pathlib import Path
import sys
import time
import tempfile
import os
from typing import List
from pathlib import Path
import streamlit as st
import sys
import tempfile
import os
import time

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorstore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder
from langchain_core.documents import Document

# Page configuration
st.set_page_config(
    page_title="RAG Document Chat",
    page_icon="🤖",
    layout="wide"
)

# CSS styling
st.markdown("""
    <style>
    .stButton > button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

def init_session_state():
    """Initialize session state variables"""
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'documents_loaded' not in st.session_state:
        st.session_state.documents_loaded = False
    if 'history' not in st.session_state:
        st.session_state.history = []
    if 'uploaded_files' not in st.session_state:
        st.session_state.uploaded_files = []
    if 'loaded_urls' not in st.session_state:
        st.session_state.loaded_urls = []

def process_uploaded_files(uploaded_files, include_urls: bool = False, extra_urls: List[str] | None = None) -> List[Document]:
    """Process uploaded files and return documents.

    Args:
        uploaded_files: list of uploaded file objects from Streamlit
        include_urls: whether to also include web URLs in processing
        extra_urls: optional list of user-provided URLs to include
    """
    documents = []
    
    # Initialize components
    llm = Config.get_llm()
    doc_processor = DocumentProcessor(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
        llm=llm
    )
    
    # If uploaded_files is provided, process them (kept commented out for URL-only mode)
    if uploaded_files:
        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            try:
                if uploaded_file.type == "application/pdf":
                    st.write(f"📄 Processing PDF: {uploaded_file.name}")
                    docs = doc_processor.load_from_pdf(tmp_file_path)
                elif uploaded_file.type == "text/plain":
                    st.write(f"📝 Processing TXT: {uploaded_file.name}")
                    docs = doc_processor.load_from_txt(tmp_file_path)
                else:
                    st.warning(f"⚠️ Unsupported file type: {uploaded_file.name}")
                    continue
                documents.extend(docs)
            except Exception as e:
                st.error(f"❌ Error processing {uploaded_file.name}: {str(e)}")
            finally:
                os.unlink(tmp_file_path)

    # Optionally include URLs
    if include_urls:
        urls_to_use = []
        if extra_urls:
            urls_to_use = extra_urls
        else:
            urls_to_use = Config.DEFAULT_URLS

        if urls_to_use:
            st.write("🌐 Loading web content...")
            url_docs = doc_processor.process_urls(urls_to_use)
            documents.extend(url_docs)

    # Split documents
    if documents:
        documents = doc_processor.split_documents(documents)

    return documents


def process_urls_only(urls: List[str]) -> List[Document]:
    """Process only web URLs and return document chunks"""
    llm = Config.get_llm()
    doc_processor = DocumentProcessor(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
        llm=llm
    )
    docs = doc_processor.process_urls(urls)
    return docs

def initialize_rag_with_documents(documents: List[Document]):
    """Initialize RAG system with provided documents"""
    try:
        llm = Config.get_llm()
        vector_store = VectorStore()
        
        # Create vector store
        vector_store.create_vectorstore(documents)
        
        # Build graph
        graph_builder = GraphBuilder(
            retriever=vector_store.get_retriever(),
            llm=llm
        )
        graph_builder.build()
        
        return graph_builder
    except Exception as e:
        st.error(f"Failed to initialize RAG: {str(e)}")
        return None

def main():
    """Main application"""
    init_session_state()
    
    # Header
    st.title("RAG Document Chat")
    st.markdown("Upload your documents and ask questions about them!")
    
    # Sidebar: primary file uploader with optional URLs
    with st.sidebar:
        st.header("📁 Upload Documents")
        st.markdown("Upload PDF or TXT files.")

        uploaded_files = st.file_uploader(
            "Choose PDF or TXT files",
            type=['pdf', 'txt'],
            accept_multiple_files=True,
            help="Upload PDF or TXT files to add to your knowledge base"
        )

        st.markdown("---")
        st.markdown("**Optional: add web URLs**")
        urls_text = st.text_area(
            "Web URLs (one per line)",
            value="\n".join(Config.DEFAULT_URLS),
            height=80
        )
        urls = [u.strip() for u in urls_text.splitlines() if u.strip()]

        include_urls = st.checkbox(
            "Include the above URLs in processing",
            value=False,
            help="If checked, the provided web URLs will also be fetched and included"
        )

        process_button = st.button("🔄 Process Documents", type="primary")

        if process_button and (uploaded_files or (include_urls and urls)):
            with st.spinner("Processing documents..."):
                documents = []

                if uploaded_files:
                    documents = process_uploaded_files(uploaded_files, include_urls=include_urls, extra_urls=urls if include_urls else None)
                else:
                    # No uploaded files, but URLs requested
                    documents = process_urls_only(urls)

                if documents:
                    st.success(f"✅ Processed {len(documents)} document chunks")

                    # Initialize RAG system
                    with st.spinner("Initializing RAG system..."):
                        rag_system = initialize_rag_with_documents(documents)

                        if rag_system:
                            st.session_state.rag_system = rag_system
                            st.session_state.documents_loaded = True
                            st.session_state.uploaded_files = [f.name for f in uploaded_files] if uploaded_files else []
                            st.session_state.loaded_urls = urls if include_urls else []
                            st.success("🎉 RAG system ready!")
                        else:
                            st.error("❌ Failed to initialize RAG system")
                else:
                    st.warning("⚠️ No documents processed")

        # Show loaded content
        if st.session_state.documents_loaded:
            st.markdown("---")
            st.markdown("### 📚 Loaded Content")
            if st.session_state.uploaded_files:
                for file_name in st.session_state.uploaded_files:
                    st.markdown(f"📄 {file_name}")
            if st.session_state.loaded_urls:
                for url in st.session_state.loaded_urls:
                    st.markdown(f"🔗 {url}")
    
    # Main chat interface
    if st.session_state.documents_loaded and st.session_state.rag_system:
        st.markdown("### 💬 Ask Questions")
        
        # Chat interface
        with st.form("chat_form"):
            question = st.text_input(
                "Your question:",
                placeholder="What would you like to know about your documents?"
            )
            submit = st.form_submit_button("Ask", type="primary")
        
        # Process question
        if submit and question:
            with st.spinner("Thinking..."):
                start_time = time.time()
                
                try:
                    result = st.session_state.rag_system.run(question)
                    elapsed_time = time.time() - start_time
                    
                    # Add to history
                    st.session_state.history.append({
                        'question': question,
                        'answer': result['answer'],
                        'retrieved_docs': result['retrieved_docs'],
                        'time': elapsed_time
                    })
                    
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")
        
        # Display chat history
        if st.session_state.history:
            st.markdown("---")
            
            for i, item in enumerate(reversed(st.session_state.history)):
                with st.container():
                    st.markdown(f"**❓ Question {len(st.session_state.history) - i}:**")
                    st.markdown(f"> {item['question']}")
                    
                    st.markdown("**💡 Answer:**")
                    st.success(item['answer'])
                    
                    # Source documents
                    with st.expander(f"📄 Sources ({len(item['retrieved_docs'])} documents)"):
                        for j, doc in enumerate(item['retrieved_docs'], 1):
                            st.text_area(
                                f"Source {j}",
                                doc.page_content[:400] + "...",
                                height=100,
                                disabled=True,
                                key=f"doc_{i}_{j}"
                            )
                    
                    st.caption(f"⏱️ Response time: {item['time']:.2f}s")
                    st.markdown("---")
    
    else:
        # Welcome message
        st.markdown("""
        ### Getting Started
        
        1. **Upload Documents** 📁 - Use the sidebar to upload PDF or TXT files
        2. **Process Documents** 🔄 - Click "Process Documents" to analyze your files
        3. **Ask Questions** 💬 - Once processed, ask questions about your documents
        
        **Supported formats:**
        - 📄 PDF files 
        - 📝 TXT files
        - 🌐 Web content
        """)

if __name__ == "__main__":
    main()