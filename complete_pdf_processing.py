"""
Quick PDF Chunker - Complete the PDF processing
-----------------------------------------------
This script completes the PDF processing by chunking the already extracted text.
"""

import os
import json
from datetime import datetime

# Constants
KNOWLEDGE_DIR = "medical_knowledge"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 100

def chunk_text(text: str) -> list:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    chunk_id = 0
    created_time = datetime.now().isoformat()
    
    while start < len(text):
        end = start + CHUNK_SIZE
        if end > len(text):
            end = len(text)
        
        chunk_text = text[start:end]
        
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
        start = end - CHUNK_OVERLAP
        
        if start >= end:
            start = end
    
    return chunks

def complete_pdf_processing():
    """Complete the PDF processing by chunking the extracted text."""
    print("=== Completing PDF Processing ===")
    
    # Read the cleaned text
    clean_text_path = os.path.join(KNOWLEDGE_DIR, "who_diabetes_guidance_clean.txt")
    
    if not os.path.exists(clean_text_path):
        print(f"Error: Clean text file not found at {clean_text_path}")
        return
    
    with open(clean_text_path, 'r', encoding='utf-8') as f:
        cleaned_text = f.read()
    
    print(f"Loaded {len(cleaned_text)} characters of cleaned text")
    
    # Create chunks
    chunks = chunk_text(cleaned_text)
    print(f"Created {len(chunks)} chunks")
    
    # Save chunks
    chunks_path = os.path.join(KNOWLEDGE_DIR, "who_diabetes_guidance_chunks.json")
    with open(chunks_path, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    
    print(f"Saved chunks to: {chunks_path}")
    
    # Create metadata
    metadata = {
        "source_file": "guidance-on-global-monitoring-for-diabetes.pdf",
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
    
    print(f"Saved metadata to: {metadata_path}")
    
    print("\n=== PDF Processing Summary ===")
    print(f"Total characters: {len(cleaned_text)}")
    print(f"Total chunks: {len(chunks)}")
    print(f"Average chunk length: {metadata['average_chunk_length']:.1f} characters")
    print("PDF processing completed successfully!")
    
    return chunks, metadata

if __name__ == "__main__":
    complete_pdf_processing()
