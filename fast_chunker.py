"""
Fast PDF Chunker - Quick completion
-----------------------------------
Simple and fast chunking for the PDF text.
"""

import os
import json
from datetime import datetime

def fast_chunk_text(text: str, chunk_size: int = 800) -> list:
    """Fast chunking without overlap for simplicity."""
    chunks = []
    chunk_id = 0
    
    for i in range(0, len(text), chunk_size):
        chunk_text = text[i:i + chunk_size]
        if len(chunk_text.strip()) > 50:
            chunk = {
                "chunk_id": chunk_id,
                "text": chunk_text.strip(),
                "start_char": i,
                "end_char": min(i + chunk_size, len(text)),
                "word_count": len(chunk_text.split())
            }
            chunks.append(chunk)
            chunk_id += 1
    
    return chunks

def complete_processing():
    """Complete the PDF processing."""
    print("=== Fast PDF Processing ===")
    
    # Read cleaned text
    with open("medical_knowledge/who_diabetes_guidance_clean.txt", 'r', encoding='utf-8') as f:
        text = f.read()
    
    print(f"Loaded {len(text)} characters")
    
    # Create chunks
    chunks = fast_chunk_text(text)
    print(f"Created {len(chunks)} chunks")
    
    # Save chunks
    with open("medical_knowledge/who_diabetes_guidance_chunks.json", 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2)
    
    # Save metadata
    metadata = {
        "total_chunks": len(chunks),
        "total_characters": len(text),
        "chunk_size": 800,
        "processing_date": datetime.now().isoformat()
    }
    
    with open("medical_knowledge/processing_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print("PDF processing completed!")
    return chunks

if __name__ == "__main__":
    complete_processing()
