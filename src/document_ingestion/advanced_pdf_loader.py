"""Advanced PDF loader with PyMuPDF for images, tables, and graphs"""

import fitz  # PyMuPDF
from typing import List, Dict, Any
from langchain_core.documents import Document
from pathlib import Path
import base64
import io
from PIL import Image

class AdvancedPDFLoader:
    """Enhanced PDF loader that extracts text, images, tables, and graphs"""
    
    def __init__(self, llm):
        self.llm = llm
    
    def load_pdf(self, file_path: str) -> List[Document]:
        """Load PDF with comprehensive content extraction"""
        
        documents = []
        pdf_doc = fitz.open(file_path)
        
        for page_num in range(len(pdf_doc)):
            page = pdf_doc.load_page(page_num)
            
            # Extract text
            text_content = page.get_text()
            
            # Extract images and analyze them
            image_descriptions = self._extract_and_analyze_images(page, page_num)
            
            # Extract tables
            table_content = self._extract_tables(page)
            
            # Combine all content
            full_content = self._combine_content(
                text_content, 
                image_descriptions, 
                table_content,
                page_num
            )
            
            if full_content.strip():
                doc = Document(
                    page_content=full_content,
                    metadata={
                        "source": str(file_path),
                        "page": page_num + 1,
                        "has_images": len(image_descriptions) > 0,
                        "has_tables": len(table_content) > 0
                    }
                )
                documents.append(doc)
        
        pdf_doc.close()
        return documents
    
    def _extract_and_analyze_images(self, page, page_num: int) -> List[str]:
        """Extract images and generate descriptions using LLM"""
        
        image_descriptions = []
        image_list = page.get_images()
        
        for img_index, img in enumerate(image_list):
            try:
                # Get image data
                xref = img[0]
                pix = fitz.Pixmap(page.parent, xref)
                
                if pix.n - pix.alpha < 4:  # GRAY or RGB
                    img_data = pix.tobytes("png")
                    
                    # Convert to base64 for LLM analysis
                    img_b64 = base64.b64encode(img_data).decode()
                    
                    # Analyze image with LLM
                    description = self._analyze_image_with_llm(img_b64, page_num, img_index)
                    if description:
                        image_descriptions.append(description)
                
                pix = None
                
            except Exception as e:
                print(f"⚠️ Error processing image {img_index} on page {page_num + 1}: {e}")
        
        return image_descriptions
    
    def _analyze_image_with_llm(self, img_b64: str, page_num: int, img_index: int) -> str:
        """Analyze image content using LLM"""
        
        prompt = f"""Analyze this image from page {page_num + 1} and describe:
1. What type of visual element it is (chart, graph, diagram, table, figure, etc.)
2. Key information, data, or concepts shown
3. Any text, labels, or numbers visible
4. How it relates to the document content

Be concise but comprehensive. Focus on extractable information."""
        
        try:
            # Note: This is a simplified version. For actual image analysis,
            # you'd need a vision-capable model like GPT-4V or similar
            response = self.llm.invoke(f"{prompt}\n\n[IMAGE_{img_index}_PAGE_{page_num + 1}]")
            return f"IMAGE ANALYSIS: {response.content}"
        except Exception as e:
            return f"IMAGE DETECTED: Visual element on page {page_num + 1} (analysis failed: {e})"
    
    def _extract_tables(self, page) -> List[str]:
        """Extract table content from page"""
        
        tables = []
        try:
            # Find tables using PyMuPDF
            tabs = page.find_tables()
            
            for tab in tabs:
                table_data = tab.extract()
                if table_data:
                    # Convert table to text format
                    table_text = self._format_table(table_data)
                    tables.append(f"TABLE:\n{table_text}")
                    
        except Exception as e:
            print(f"⚠️ Error extracting tables: {e}")
        
        return tables
    
    def _format_table(self, table_data: List[List]) -> str:
        """Format table data as readable text"""
        
        if not table_data:
            return ""
        
        formatted_rows = []
        for row in table_data:
            # Clean and join cells
            clean_row = [str(cell).strip() if cell else "" for cell in row]
            formatted_rows.append(" | ".join(clean_row))
        
        return "\n".join(formatted_rows)
    
    def _combine_content(self, text: str, images: List[str], tables: List[str], page_num: int) -> str:
        """Combine all extracted content into a single document"""
        
        content_parts = [f"PAGE {page_num + 1}:\n"]
        
        if text.strip():
            content_parts.append(f"TEXT CONTENT:\n{text.strip()}")
        
        if tables:
            content_parts.append("\n".join(tables))
        
        if images:
            content_parts.append("\n".join(images))
        
        return "\n\n".join(content_parts)