"""
PDF Text Extractor for RAG Knowledge Base
-----------------------------------------
This script extracts text from the WHO diabetes guidance PDF
and processes it for the RAG system.
"""

import os
import json
import re
from typing import List, Dict
import PyPDF2
from datetime import datetime

# Constants
KNOWLEDGE_DIR = "medical_knowledge"
CHUNK_SIZE = 1000  # Characters per chunk
CHUNK_OVERLAP = 100  # Characters overlap between chunks

def create_knowledge_directory():
    """Create medical knowledge directory if it doesn't exist."""
    if not os.path.exists(KNOWLEDGE_DIR):
        os.makedirs(KNOWLEDGE_DIR)
        print(f"Created medical knowledge directory: {KNOWLEDGE_DIR}")

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract all text from PDF file.
    
    Parameters:
    -----------
    pdf_path : str
        Path to the PDF file
        
    Returns:
    --------
    text : str
        Extracted text from PDF
    """
    print(f"Extracting text from: {pdf_path}")
    
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                page_text = page.extract_text()
                text += f"\n\n--- Page {page_num + 1} ---\n\n"
                text += page_text
                
        print(f"Extracted {len(text)} characters from PDF")
        return text
        
    except Exception as e:
        print(f"Error extracting text from PDF: {str(e)}")
        raise

def clean_text(text: str) -> str:
    """
    Clean extracted text by removing artifacts and normalizing.
    
    Parameters:
    -----------
    text : str
        Raw extracted text
        
    Returns:
    --------
    cleaned_text : str
        Cleaned text
    """
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove page number markers
    text = re.sub(r'--- Page \d+ ---', '', text)
    
    # Fix common PDF artifacts
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)  # Add space between words
    
    # Remove excessive newlines
    text = re.sub(r'\n\s*\n', '\n\n', text)
    
    return text.strip()

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[Dict]:
    """
    Split text into overlapping chunks for better RAG retrieval.
    
    Parameters:
    -----------
    text : str
        Input text to chunk
    chunk_size : int
        Size of each chunk in characters
    overlap : int
        Overlap between chunks in characters
        
    Returns:
    --------
    chunks : List[Dict]
        List of chunk dictionaries with metadata
    """
    chunks = []
    start = 0
    chunk_id = 0
    created_time = datetime.now().isoformat()  # Generate once
    
    while start < len(text):
        end = start + chunk_size
        
        # If this is the last chunk, take whatever remains
        if end > len(text):
            end = len(text)
        
        chunk_text = text[start:end]
        
        # Skip very small chunks at the end
        if len(chunk_text.strip()) < 50:
            break
        
        chunk = {
            "chunk_id": chunk_id,
            "text": chunk_text.strip(),
            "start_char": start,
            "end_char": end,
            "word_count": len(chunk_text.split()),
            "created_at": created_time
        }
        
        chunks.append(chunk)
        chunk_id += 1
        
        # Move start position with overlap
        start = end - overlap
        
        # If overlap would cause infinite loop, move forward
        if start >= end:
            start = end
    
    print(f"Created {len(chunks)} text chunks")
    return chunks

def save_chunks_to_file(chunks: List[Dict], output_path: str):
    """
    Save chunks to JSON file.
    
    Parameters:
    -----------
    chunks : List[Dict]
        List of chunk dictionaries
    output_path : str
        Path to save the chunks file
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    
    print(f"Saved {len(chunks)} chunks to: {output_path}")

def save_original_text(text: str, output_path: str):
    """
    Save original extracted text for reference.
    
    Parameters:
    -----------
    text : str
        Extracted text
    output_path : str
        Path to save the text file
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(text)
    
    print(f"Saved original text to: {output_path}")

def process_pdf_for_rag(pdf_path: str):
    """
    Complete pipeline to process PDF for RAG system.
    
    Parameters:
    -----------
    pdf_path : str
        Path to the PDF file
    """
    print("=== Processing PDF for RAG Knowledge Base ===")
    
    # Create knowledge directory
    create_knowledge_directory()
    
    # Extract text from PDF
    raw_text = extract_text_from_pdf(pdf_path)
    
    # Save original text
    original_text_path = os.path.join(KNOWLEDGE_DIR, "who_diabetes_guidance_raw.txt")
    save_original_text(raw_text, original_text_path)
    
    # Clean text
    cleaned_text = clean_text(raw_text)
    
    # Save cleaned text
    cleaned_text_path = os.path.join(KNOWLEDGE_DIR, "who_diabetes_guidance_clean.txt")
    save_original_text(cleaned_text, cleaned_text_path)
    
    # Create chunks
    chunks = chunk_text(cleaned_text)
    
    # Save chunks
    chunks_path = os.path.join(KNOWLEDGE_DIR, "who_diabetes_guidance_chunks.json")
    save_chunks_to_file(chunks, chunks_path)
    
    # Create metadata
    metadata = {
        "source_file": os.path.basename(pdf_path),
        "processing_date": datetime.now().isoformat(),
        "total_chunks": len(chunks),
        "total_characters": len(cleaned_text),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "average_chunk_length": sum(len(chunk["text"]) for chunk in chunks) / len(chunks) if chunks else 0
    }
    
    metadata_path = os.path.join(KNOWLEDGE_DIR, "processing_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Saved processing metadata to: {metadata_path}")
    
    print("\n=== PDF Processing Summary ===")
    print(f"Source: {pdf_path}")
    print(f"Total characters: {len(cleaned_text)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Average chunk length: {metadata['average_chunk_length']:.1f} characters")
    print("Ready for embedding and vector storage!")
    
    return chunks, metadata

def main():
    """Main function to process the WHO diabetes guidance PDF."""
    pdf_path = "guidance-on-global-monitoring-for-diabetes.pdf"
    
    if not os.path.exists(pdf_path):
        print(f"Error: PDF file not found at {pdf_path}")
        return
    
    try:
        chunks, metadata = process_pdf_for_rag(pdf_path)
        print("\n=== PDF Processing Completed Successfully ===")
        print("Medical knowledge base is ready for RAG implementation!")
        
    except Exception as e:
        print(f"Error processing PDF: {str(e)}")
        raise

if __name__ == "__main__":
    main()
