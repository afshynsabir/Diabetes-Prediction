"""
MCP Server for Diabetes Prediction Chatbot
------------------------------------------
Model Context Protocol server that connects chatbot frontend
with prediction model and RAG knowledge base.
"""

import os
import json
import pickle
import numpy as np
from typing import Dict, List, Any, Optional
from datetime import datetime
import logging
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Debug: Check if Gemini API key is loaded
gemini_key = os.getenv('GEMINI_API_KEY')
if gemini_key:
    logger.info(f"Gemini API key loaded: {gemini_key[:20]}...")
else:
    logger.warning("Gemini API key not found in environment variables")

# MCP Server imports (using simple HTTP server for now)
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import json

# Import our components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Import Gemini service
from gemini_service import generate_enhanced_response
from enhanced_assessment import enhance_prediction_result

# Constants
MODELS_DIR = "models"
VECTOR_DB_DIR = "vector_db"
KNOWLEDGE_DIR = "medical_knowledge"
PORT = 8080

class DiabetesPredictionService:
    """Service for diabetes predictions using trained model."""
    
    def __init__(self):
        self.model = None
        self.feature_names = None
        self.metadata = None
        self.load_model()
    
    def load_model(self):
        """Load the trained logistic regression model."""
        try:
            # Load model pipeline
            model_path = os.path.join(MODELS_DIR, "logistic_regression_pipeline.pkl")
            with open(model_path, 'rb') as f:
                self.model = pickle.load(f)
            
            # Load feature names
            feature_names_path = os.path.join(MODELS_DIR, "feature_names.json")
            with open(feature_names_path, 'r') as f:
                self.feature_names = json.load(f)
            
            # Load metadata
            metadata_path = os.path.join(MODELS_DIR, "model_metadata.json")
            with open(metadata_path, 'r') as f:
                self.metadata = json.load(f)
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def predict(self, user_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make diabetes prediction based on user data.
        
        Parameters:
        -----------
        user_data : dict
            Dictionary containing user health metrics
            
        Returns:
        --------
        prediction_result : dict
            Prediction with probability and risk category
        """
        try:
            # Prepare input data in correct order
            input_data = []
            for feature in self.feature_names:
                value = user_data.get(feature, 0)
                input_data.append(value)
            
            # Create DataFrame with proper column names
            import pandas as pd
            input_df = pd.DataFrame([input_data], columns=self.feature_names)
            
            # Make prediction
            prediction = self.model.predict(input_df)[0]
            probability = self.model.predict_proba(input_df)[0][1]
            
            # Determine risk category
            if probability < 0.3:
                risk_category = "Low Risk (Non-diabetic)"
            elif probability < 0.7:
                risk_category = "Borderline (Pre-diabetic)"
            else:
                risk_category = "High Risk (Diabetic)"
            
            return {
                "prediction": int(prediction),
                "probability": float(probability),
                "risk_category": risk_category,
                "confidence": "High" if 0.2 < probability < 0.8 else "Medium",
                "features_used": self.feature_names,
                "model_type": self.metadata["model_type"]
            }
            
        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            raise

class RAGKnowledgeService:
    """Service for retrieving medical knowledge using RAG."""
    
    def __init__(self):
        self.vectorizer = None
        self.embeddings = None
        self.chunks = None
        self.load_vector_db()
    
    def load_vector_db(self):
        """Load the vector database."""
        try:
            # Load vectorizer
            vectorizer_path = os.path.join(VECTOR_DB_DIR, "tfidf_vectorizer.pkl")
            with open(vectorizer_path, 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            # Load embeddings
            embeddings_path = os.path.join(VECTOR_DB_DIR, "embeddings.npy")
            self.embeddings = np.load(embeddings_path)
            
            # Load chunks
            chunks_path = os.path.join(VECTOR_DB_DIR, "chunks_with_embeddings.json")
            with open(chunks_path, 'r', encoding='utf-8') as f:
                self.chunks = json.load(f)
            
            logger.info("Vector database loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading vector database: {str(e)}")
            raise
    
    def retrieve_knowledge(self, query: str, top_k: int = 3) -> List[Dict]:
        """
        Retrieve relevant medical knowledge for a query.
        
        Parameters:
        -----------
        query : str
            User query or topic
        top_k : int
            Number of top results to return
            
        Returns:
        --------
        relevant_chunks : list
            List of relevant text chunks with metadata
        """
        try:
            # Transform query
            query_embedding = self.vectorizer.transform([query])
            
            # Calculate similarities
            similarities = cosine_similarity(query_embedding, self.embeddings).flatten()
            
            # Get top results
            top_indices = np.argsort(similarities)[-top_k:][::-1]
            
            results = []
            for idx in top_indices:
                chunk = self.chunks[idx].copy()
                chunk["similarity_score"] = float(similarities[idx])
                
                # Filter out metadata-only chunks (less than 50 characters of meaningful content)
                text = chunk.get("text", "")
                meaningful_text = text.replace("Guidance on global monitoring for diabetes", "").strip()
                
                if len(meaningful_text) > 50 and similarities[idx] > 0.1:  # Minimum similarity threshold
                    # Clean up the text to remove metadata
                    if "ISBN" in text or "World Health Organization 2024" in text:
                        # Split and keep only meaningful content
                        parts = text.split("Some rights reserved")
                        if len(parts) > 1:
                            meaningful_parts = parts[1].split(".")
                            if len(meaningful_parts) > 1:
                                chunk["text"] = ".".join(meaningful_parts[1:]).strip()
                    
                    results.append(chunk)
            
            # If no good results found, return general diabetes information
            if not results:
                return [{
                    "chunk_id": 999,
                    "text": "Diabetes is a chronic disease that occurs when the pancreas is no longer able to make insulin, or when the body cannot make good use of the insulin it produces. Common symptoms include increased thirst, frequent urination, unexplained weight loss, fatigue, and blurred vision. Prevention strategies include maintaining a healthy weight, regular physical activity, and a balanced diet.",
                    "similarity_score": 0.5
                }]
            
            return results[:top_k]
            
        except Exception as e:
            logger.error(f"Knowledge retrieval error: {str(e)}")
            return []

class MCPRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler for MCP server."""
    
    # Initialize services (class-level to avoid reloading)
    prediction_service = None
    knowledge_service = None
    
    def __init__(self, *args, **kwargs):
        # Initialize services if not already done
        if not MCPRequestHandler.prediction_service:
            MCPRequestHandler.prediction_service = DiabetesPredictionService()
        if not MCPRequestHandler.knowledge_service:
            MCPRequestHandler.knowledge_service = RAGKnowledgeService()
        
        super().__init__(*args, **kwargs)
    
    def do_GET(self):
        """Handle GET requests."""
        if self.path == '/health':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header("Access-Control-Allow-Origin", "http://localhost:8000")
            self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            response = {
                "status": "healthy",
                "timestamp": datetime.now().isoformat(),
                "services": {
                    "prediction": "ready",
                    "knowledge": "ready"
                }
            }
            self.wfile.write(json.dumps(response).encode())
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_POST(self):
        """Handle POST requests."""
        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length)
        
        try:
            data = json.loads(post_data.decode('utf-8'))
            
            if self.path == '/predict':
                response = self.handle_prediction(data)
            elif self.path == '/knowledge':
                response = self.handle_knowledge_query(data)
            elif self.path == '/chatbot':
                response = self.handle_chatbot_request(data)
            else:
                response = {"error": "Endpoint not found"}
                self.send_response(404)
            
            self.send_json_response(response)
            
        except Exception as e:
            error_response = {"error": str(e)}
            self.send_json_response(error_response, status=500)
    
    def handle_prediction(self, data: Dict) -> Dict:
        """Handle diabetes prediction request with enhanced assessment."""
        try:
            # Get basic prediction
            basic_result = self.prediction_service.predict(data)
            
            # Enhance with detailed assessment
            enhanced_result = enhance_prediction_result(basic_result, data)
            
            return {
                "success": True,
                "prediction": enhanced_result
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def handle_knowledge_query(self, data: Dict) -> Dict:
        """Handle knowledge retrieval request."""
        try:
            query = data.get("query", "")
            top_k = data.get("top_k", 3)
            
            results = self.knowledge_service.retrieve_knowledge(query, top_k)
            
            return {
                "success": True,
                "query": query,
                "results": results
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def handle_chatbot_request(self, data: Dict) -> Dict:
        """Handle combined chatbot request with enhanced predictions and Gemini responses."""
        try:
            # Extract user query and prediction from request
            query = data.get("query", "")
            prediction_result = data.get("prediction")  # Get prediction from request
            
            # Get relevant knowledge (limited to 2 chunks)
            knowledge_results = []
            if query:
                knowledge_results = self.knowledge_service.retrieve_knowledge(query, top_k=2)
            
            # Generate enhanced response using Gemini with structured context
            enhanced_response = generate_enhanced_response(query, prediction_result, knowledge_results)
            
            return {
                "success": True,
                "prediction": prediction_result,
                "knowledge": knowledge_results,
                "enhanced_response": enhanced_response,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def do_OPTIONS(self):
        """Handle CORS preflight requests."""
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "http://localhost:8000")
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Max-Age", "86400")
        self.end_headers()
    
    def send_json_response(self, data: Dict, status: int = 200):
        """Send JSON response with proper CORS headers."""
        self.send_response(status)
        self.send_header('Content-type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', 'http://localhost:8000')
        self.send_header('Access-Control-Allow-Methods', 'POST, GET, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
        self.wfile.write(json.dumps(data, indent=2).encode())

def start_mcp_server():
    """Start the MCP server."""
    server_address = ('', PORT)
    httpd = HTTPServer(server_address, MCPRequestHandler)
    
    print(f"=== MCP Server Started ===")
    print(f"Server running on port {PORT}")
    print(f"Health check: http://localhost:{PORT}/health")
    print(f"Prediction endpoint: http://localhost:{PORT}/predict")
    print(f"Knowledge endpoint: http://localhost:{PORT}/knowledge")
    print(f"Chatbot endpoint: http://localhost:{PORT}/chatbot")
    print("Press Ctrl+C to stop the server")
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped by user")
        httpd.shutdown()

if __name__ == "__main__":
    start_mcp_server()
