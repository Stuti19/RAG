"""Document processing module for loading and splitting documents"""

from typing import List
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from typing import List, Union
from pathlib import Path
from langchain_community.document_loaders import (
    WebBaseLoader,
    TextLoader
)
from .advanced_pdf_loader import AdvancedPDFLoader

class DocumentProcessor:
    """Handles document loading and processing"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 100, llm=None):
        """
        Initialize document processor
        
        Args:
            chunk_size: Size of text chunks (increased for richer content)
            chunk_overlap: Overlap between chunks
            llm: Language model for image analysis
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.llm = llm
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        if llm:
            self.pdf_loader = AdvancedPDFLoader(llm)
    def load_from_url(self, url: str) -> List[Document]:
        """Load document(s) from a URL"""
        loader = WebBaseLoader(url)
        return loader.load()

    def load_from_pdf_dir(self, directory: Union[str, Path]) -> List[Document]:
        """Load documents from all PDFs inside a directory"""
        loader = PyPDFDirectoryLoader(str(directory))
        return loader.load()

    def load_from_txt(self, file_path: Union[str, Path]) -> List[Document]:
        """Load document(s) from a TXT file"""
        loader = TextLoader(str(file_path), encoding="utf-8")
        return loader.load()

    def load_from_pdf(self, file_path: Union[str, Path]) -> List[Document]:
        """Load document(s) from a PDF file with advanced processing"""
        if self.pdf_loader:
            return self.pdf_loader.load_pdf(str(file_path))
        else:
            from langchain_community.document_loaders import PyPDFLoader
            loader = PyPDFLoader(str(file_path))
            return loader.load()
    
    def load_from_data_folder(self) -> List[Document]:
        """Load all documents from data folder with advanced processing"""
        docs: List[Document] = []
        data_path = Path("data")
        
        if not data_path.exists():
            print("⚠️ Data folder not found")
            return docs
            
        # Load PDFs with advanced processing
        pdf_files = list(data_path.glob("*.pdf"))
        for pdf_file in pdf_files:
            print(f"📄 Loading PDF with image/table analysis: {pdf_file.name}")
            if self.pdf_loader:
                docs.extend(self.pdf_loader.load_pdf(str(pdf_file)))
            else:
                print("⚠️ No LLM provided, using basic PDF loading")
                from langchain_community.document_loaders import PyPDFLoader
                loader = PyPDFLoader(str(pdf_file))
                docs.extend(loader.load())
        
        # Load text files
        txt_files = list(data_path.glob("*.txt"))
        for txt_file in txt_files:
            print(f"📝 Loading TXT: {txt_file.name}")
            loader = TextLoader(str(txt_file), encoding="utf-8")
            docs.extend(loader.load())
            
        return docs
    
    def load_documents(self, sources: List[str]) -> List[Document]:
        """
        Load documents from URLs and local data folder

        Args:
            sources: List of URLs (local files loaded automatically)

        Returns:
            List of loaded documents
        """
        docs: List[Document] = []
        
        # Load from URLs
        for src in sources:
            if src.startswith("http://") or src.startswith("https://"):
                print(f"🌐 Loading URL: {src}")
                docs.extend(self.load_from_url(src))
        
        # NOTE: Loading from local `data/` folder is disabled per runtime configuration
        # and user request. If you want to re-enable local data ingestion, uncomment
        # the following line.
        # docs.extend(self.load_from_data_folder())
        
        return docs
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks
        
        Args:
            documents: List of documents to split
            
        Returns:
            List of split documents
        """
        return self.splitter.split_documents(documents)
    
    def process_urls(self, urls: List[str]) -> List[Document]:
        """
        Complete pipeline to load and split documents
        
        Args:
            urls: List of URLs to process
            
        Returns:
            List of processed document chunks
        """
        docs = self.load_documents(urls)
        return self.split_documents(docs)