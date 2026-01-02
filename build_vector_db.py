"""
RAG Vector Database Setup
-------------------------
Creates embeddings and vector database for the diabetes knowledge base.
"""

import os
import json
import pickle
import numpy as np
from typing import List, Dict, Tuple
from datetime import datetime

# For embeddings (using simple TF-IDF for now, can upgrade to sentence transformers)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Constants
KNOWLEDGE_DIR = "medical_knowledge"
VECTOR_DB_DIR = "vector_db"

def create_vector_db_directory():
    """Create vector database directory."""
    if not os.path.exists(VECTOR_DB_DIR):
        os.makedirs(VECTOR_DB_DIR)
        print(f"Created vector database directory: {VECTOR_DB_DIR}")

def load_chunks() -> List[Dict]:
    """Load text chunks from JSON file."""
    chunks_path = os.path.join(KNOWLEDGE_DIR, "who_diabetes_guidance_chunks.json")
    
    with open(chunks_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    
    print(f"Loaded {len(chunks)} text chunks")
    return chunks

def create_embeddings(chunks: List[Dict]) -> Tuple[TfidfVectorizer, np.ndarray]:
    """
    Create TF-IDF embeddings for text chunks.
    
    Returns:
    --------
    vectorizer : TfidfVectorizer
        Fitted TF-IDF vectorizer
    embeddings : np.ndarray
        Embeddings matrix for all chunks
    """
    print("Creating TF-IDF embeddings...")
    
    # Extract text from chunks
    texts = [chunk["text"] for chunk in chunks]
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.8
    )
    
    # Fit and transform
    embeddings = vectorizer.fit_transform(texts)
    
    print(f"Created embeddings with shape: {embeddings.shape}")
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    return vectorizer, embeddings

def save_vector_database(vectorizer: TfidfVectorizer, embeddings: np.ndarray, chunks: List[Dict]):
    """Save vector database components."""
    print("Saving vector database...")
    
    # Save vectorizer
    vectorizer_path = os.path.join(VECTOR_DB_DIR, "tfidf_vectorizer.pkl")
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"Saved vectorizer: {vectorizer_path}")
    
    # Save embeddings (convert to dense for easier handling)
    embeddings_dense = embeddings.toarray()
    embeddings_path = os.path.join(VECTOR_DB_DIR, "embeddings.npy")
    np.save(embeddings_path, embeddings_dense)
    print(f"Saved embeddings: {embeddings_path}")
    
    # Save chunks with index mapping
    chunks_with_embeddings = []
    for i, chunk in enumerate(chunks):
        chunk["embedding_index"] = i
        chunks_with_embeddings.append(chunk)
    
    chunks_path = os.path.join(VECTOR_DB_DIR, "chunks_with_embeddings.json")
    with open(chunks_path, 'w', encoding='utf-8') as f:
        json.dump(chunks_with_embeddings, f, indent=2)
    print(f"Saved chunks with embeddings: {chunks_path}")
    
    # Save metadata
    metadata = {
        "embedding_model": "TF-IDF",
        "embedding_dim": embeddings_dense.shape[1],
        "num_chunks": len(chunks),
        "created_date": datetime.now().isoformat(),
        "vectorizer_params": {
            "max_features": 5000,
            "ngram_range": [1, 2],
            "min_df": 2,
            "max_df": 0.8
        }
    }
    
    metadata_path = os.path.join(VECTOR_DB_DIR, "vector_db_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved metadata: {metadata_path}")

def test_retrieval(vectorizer: TfidfVectorizer, embeddings: np.ndarray, chunks: List[Dict]):
    """Test the retrieval system."""
    print("\n=== Testing Retrieval System ===")
    
    # Test queries
    test_queries = [
        "diabetes symptoms",
        "blood sugar levels",
        "diabetes prevention",
        "glucose monitoring"
    ]
    
    for query in test_queries:
        print(f"\nQuery: '{query}'")
        
        # Transform query
        query_embedding = vectorizer.transform([query])
        
        # Calculate similarities
        similarities = cosine_similarity(query_embedding, embeddings).flatten()
        
        # Get top 3 results
        top_indices = np.argsort(similarities)[-3:][::-1]
        
        for i, idx in enumerate(top_indices):
            similarity = similarities[idx]
            chunk_text = chunks[idx]["text"][:200] + "..." if len(chunks[idx]["text"]) > 200 else chunks[idx]["text"]
            print(f"  {i+1}. Similarity: {similarity:.3f}")
            print(f"     Text: {chunk_text}")

def build_vector_database():
    """Complete pipeline to build vector database."""
    print("=== Building Vector Database for RAG ===")
    
    # Create directories
    create_vector_db_directory()
    
    # Load chunks
    chunks = load_chunks()
    
    # Create embeddings
    vectorizer, embeddings = create_embeddings(chunks)
    
    # Save vector database
    save_vector_database(vectorizer, embeddings, chunks)
    
    # Test retrieval
    test_retrieval(vectorizer, embeddings, chunks)
    
    print("\n=== Vector Database Built Successfully ===")
    print("Ready for RAG integration!")
    
    return vectorizer, embeddings, chunks

def main():
    """Main function."""
    try:
        vectorizer, embeddings, chunks = build_vector_database()
        print("Vector database setup completed!")
        
    except Exception as e:
        print(f"Error building vector database: {str(e)}")
        raise

if __name__ == "__main__":
    main()
