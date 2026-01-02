"""
Gemini API Integration for Enhanced Chatbot
-------------------------------------------
Integrates Google Gemini API for natural, conversational responses
combined with medical knowledge from RAG system.
"""

import os
import json
import logging
from typing import Dict, List, Any, Optional
from google import genai
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def verify_gemini_api():
    """Verify Gemini API connectivity with actual test call."""
    try:
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            logger.error("❌ Gemini API key not found")
            return False
            
        logger.info("🔍 Verifying Gemini API connectivity...")
        client = genai.Client(api_key=api_key)
        
        # Test with minimal call using correct model name
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents="Reply with OK"
        )
        
        if response and response.text and "OK" in response.text:
            logger.info("✅ Gemini API verified and working")
            return True
        else:
            logger.error("❌ Gemini API response invalid")
            return False
            
    except Exception as e:
        logger.error(f"❌ Gemini API verification failed: {e}")
        return False

# Verify Gemini API at module initialization
GEMINI_AVAILABLE = verify_gemini_api()

class GeminiChatService:
    """Service for generating conversational responses using Gemini API."""
    
    def __init__(self, api_key: str = None):
        """Initialize Gemini service with API key."""
        self.api_key = api_key or os.getenv('GEMINI_API_KEY')
        self.gemini_available = GEMINI_AVAILABLE  # Use verification result
        
        if not self.gemini_available:
            logger.warning("Gemini API not available - using fallback responses")
            self.client = None
        else:
            logger.info("Gemini API verified - initializing client")
            try:
                self.client = genai.Client(api_key=self.api_key)
                logger.info("Gemini client initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize Gemini client: {str(e)}")
                self.client = None
    
    def generate_medical_response(self, user_query: str, prediction_result: Dict = None, 
                                 knowledge_chunks: List[Dict] = None) -> Dict[str, Any]:
        """
        Generate a comprehensive medical response using Gemini API.
        
        Parameters:
        -----------
        user_query : str
            User's question or concern
        prediction_result : dict
            Diabetes prediction results
        knowledge_chunks : list
            Relevant medical knowledge from RAG
            
        Returns:
        --------
        response : dict
            Generated response with metadata
        """
        if not self.client:
            return self._generate_fallback_response(user_query, prediction_result, knowledge_chunks)
        
        try:
            # Build context for Gemini
            context = self._build_context(user_query, prediction_result, knowledge_chunks)
            
            # Generate response using new SDK
            response = self.client.models.generate_content(
                model="gemini-2.5-flash",
                contents=context
            )
            
            # Parse and structure the response
            structured_response = self._parse_gemini_response(response.text, prediction_result)
            
            return {
                "success": True,
                "gemini_status": "active",
                "response": structured_response,
                "sources_used": len(knowledge_chunks) if knowledge_chunks else 0,
                "has_prediction": prediction_result is not None,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Gemini API error: {str(e)}")
            # Return error response
            return {
                "success": False,
                "gemini_status": "error",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
    
    def _build_context(self, user_query: str, prediction_result: Dict = None, 
                      knowledge_chunks: List[Dict] = None) -> str:
        """Build comprehensive context for Gemini API."""
        context_parts = []
        
        # System prompt with strict priority rules
        context_parts.append("""
You are a diabetes medical assistant.

RESPONSE PRIORITY RULES:
1. If prediction data exists → Answer ONLY about the prediction
2. Use RAG knowledge ONLY if it directly supports the specific question
3. Keep answers concise (5-7 lines max)
4. Do NOT explain general diabetes unless explicitly asked
5. Do NOT repeat disclaimers

PREDICTION QUESTIONS (examples: "explain my results", "what does my risk mean"):
- Reference the actual risk category and probability
- Explain what it means in simple terms
- No general diabetes information

GENERAL QUESTIONS (examples: "what are symptoms", "prevention tips"):
- Direct answer only (3-5 sentences)
- Use RAG knowledge if relevant
- No prediction context needed

ALWAYS END WITH: "This is educational information only. Please consult a qualified healthcare professional for personal medical advice."
        """)
        
        # Add prediction context if available (priority rule #1)
        if prediction_result:
            # Extract basic prediction from enhanced result
            basic_prediction = prediction_result
            if "basic_prediction" in prediction_result:
                basic_prediction = prediction_result["basic_prediction"]
            
            context_parts.append(f"""
USER PREDICTION CONTEXT:
- Risk Category: {basic_prediction.get('risk_category', 'Unknown')}
- Probability: {basic_prediction.get('probability', 0) * 100:.1f}%
- Confidence: {basic_prediction.get('confidence', 'Unknown')}
- Model: {basic_prediction.get('model_type', 'Unknown')}
            """)
        
        # Add medical knowledge context ONLY for general questions (priority rule #2)
        if knowledge_chunks and not prediction_result:
            context_parts.append("\nRELEVANT MEDICAL KNOWLEDGE (summarized):")
            for i, chunk in enumerate(knowledge_chunks[:2]):  # Limit to top 2 chunks
                # Summarize chunk to first 100 characters
                text = chunk['text'][:100] + "..." if len(chunk['text']) > 100 else chunk['text']
                context_parts.append(f"\n{i+1}. {text}")
        
        # Add user query
        context_parts.append(f"\nUSER QUESTION: {user_query}")
        
        # Response instructions - ultra-concise
        context_parts.append("""
Provide a direct answer (3-5 sentences max):
1. Answer ONLY the user's specific question
2. No extra information unless requested
3. Use prediction context only if asked about results
4. Use medical knowledge only for general questions
5. Always end with the required disclaimer
        """)
        
        return "\n".join(context_parts)
    
    def _parse_gemini_response(self, gemini_text: str, prediction_result: Dict = None) -> Dict[str, Any]:
        """Parse and structure Gemini's response."""
        return {
            "main_response": gemini_text,
            "risk_summary": self._extract_risk_summary(prediction_result) if prediction_result else None,
            "recommendations": self._extract_recommendations(gemini_text),
            "disclaimer": "This is educational information only, not medical advice. Please consult a qualified healthcare professional for personal medical decisions.",
            "follow_up_questions": self._generate_follow_up_questions(prediction_result)
        }
    
    def _extract_risk_summary(self, prediction_result: Dict = None) -> str:
        """Extract risk summary from prediction results."""
        if not prediction_result:
            return "No prediction data available. Please complete a health assessment first."
        
        # Handle both basic and enhanced prediction formats
        basic_prediction = prediction_result
        if "basic_prediction" in prediction_result:
            basic_prediction = prediction_result["basic_prediction"]
        
        risk_category = basic_prediction.get('risk_category', '')
        probability = basic_prediction.get('probability', 0) * 100
        
        if 'Low' in risk_category or 'Non-diabetic' in risk_category:
            return f"Your diabetes risk appears low ({probability:.1f}% probability). Continue maintaining healthy lifestyle habits."
        elif 'Borderline' in risk_category or 'Pre-diabetic' in risk_category:
            return f"You're in the pre-diabetic range ({probability:.1f}% probability). Consider consulting with a healthcare provider for proper evaluation."
        elif 'High' in risk_category or 'Diabetic' in risk_category:
            return f"Your diabetes risk appears elevated ({probability:.1f}% probability). It's important to consult with a healthcare provider promptly."
        else:
            return f"Your diabetes risk assessment shows {probability:.1f}% probability. Please consult with a healthcare provider for proper interpretation."
    
    def _extract_recommendations(self, response_text: str) -> List[str]:
        """Extract actionable recommendations from response."""
        # Simple keyword-based extraction - could be enhanced with NLP
        recommendations = []
        
        lines = response_text.split('\n')
        for line in lines:
            if any(keyword in line.lower() for keyword in ['recommend', 'should', 'consider', 'advise']):
                recommendations.append(line.strip())
        
        return recommendations[:3]  # Return top 3 recommendations
    
    def _generate_follow_up_questions(self, prediction_result: Dict = None) -> List[str]:
        """Generate relevant follow-up questions."""
        questions = [
            "Would you like to know more about diabetes prevention strategies?",
            "Do you have questions about specific risk factors?",
            "Would you like information about diabetes symptoms?",
            "Are you interested in learning about dietary recommendations?"
        ]
        
        if prediction_result:
            if 'Borderline' in prediction_result.get('risk_category', ''):
                questions.append("Would you like to know what steps to take for pre-diabetes management?")
            elif 'High' in prediction_result.get('risk_category', ''):
                questions.append("Would you like information about when to see a doctor?")
        
        return questions[:3]
    
    def _generate_fallback_response(self, user_query: str, prediction_result: Dict = None, 
                                   knowledge_chunks: List[Dict] = None) -> Dict[str, Any]:
        """Generate fallback response when Gemini API is unavailable."""
        
        # Build precise, question-specific response
        query_lower = user_query.lower()
        
        # Handle symptoms question
        if 'symptom' in query_lower:
            response_text = "Common diabetes symptoms include increased thirst, frequent urination, unexplained weight loss, fatigue, and blurred vision."
        
        # Handle prevention/precautions question  
        elif 'prevent' in query_lower or 'precaution' in query_lower:
            response_text = "Pre-diabetes precautions include maintaining a healthy weight, regular physical activity (150 minutes per week), balanced diet rich in vegetables and whole grains, and limiting processed foods and sugary beverages."
        
        # Handle results/prediction questions
        elif any(keyword in query_lower for keyword in ['result', 'prediction', 'risk', 'assessment']):
            if prediction_result:
                basic_prediction = prediction_result
                if "basic_prediction" in prediction_result:
                    basic_prediction = prediction_result["basic_prediction"]
                risk_cat = basic_prediction.get('risk_category', 'Unknown')
                prob = basic_prediction.get('probability', 0) * 100
                response_text = f"Your risk assessment shows {risk_cat} ({prob:.1f}% probability). This indicates your likelihood of having diabetes based on the health metrics provided."
            else:
                response_text = "Please complete a health assessment first to get your prediction results."
        
        # Handle general diabetes questions
        elif 'diabet' in query_lower:
            response_text = "Diabetes is a chronic condition affecting how your body processes blood sugar. Type 1 is autoimmune, while Type 2 is often lifestyle-related and more common."
        
        # Default response
        else:
            response_text = "I can help with diabetes-related questions including symptoms, prevention, and risk assessment. Please ask a specific question."
        
        # Add disclaimer
        response_text += "\n\nThis is educational information only. Please consult a qualified healthcare professional for personal medical decisions."
        
        return {
            "success": True,
            "gemini_status": "fallback",
            "response": {
                "main_response": response_text,
                "risk_summary": None,
                "recommendations": [],
                "disclaimer": None,  # Remove disclaimer - already in response text
                "follow_up_questions": []
            },
            "sources_used": 0,
            "has_prediction": prediction_result is not None,
            "timestamp": datetime.now().isoformat()
        }

# Initialize Gemini service (will use fallback if no API key)
gemini_service = GeminiChatService()

def generate_enhanced_response(user_query: str, prediction_result: Dict = None, 
                              knowledge_chunks: List[Dict] = None) -> Dict[str, Any]:
    """
    Generate enhanced chatbot response using Gemini API.
    
    Parameters:
    -----------
    user_query : str
        User's question
    prediction_result : dict
        Diabetes prediction results
    knowledge_chunks : list
        Medical knowledge from RAG
        
    Returns:
    --------
    enhanced_response : dict
        Structured response with Gemini-generated content
    """
    return gemini_service.generate_medical_response(user_query, prediction_result, knowledge_chunks)

if __name__ == "__main__":
    # Test the Gemini service
    test_query = "What are the main symptoms of diabetes?"
    test_prediction = {
        "risk_category": "Borderline (Pre-diabetic)",
        "probability": 0.45,
        "confidence": "High"
    }
    
    result = generate_enhanced_response(test_query, test_prediction)
    print(json.dumps(result, indent=2))
