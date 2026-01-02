# Diabetes Prediction Chatbot - Complete System

## 🎯 Project Overview
A comprehensive diabetes prediction chatbot that combines machine learning predictions with medical knowledge retrieval and conversational AI.

## 🏗️ System Architecture

### Phase 1: Foundation ✅
- **✅ Trained Model**: Logistic regression model saved from existing pipeline
- **✅ RAG Knowledge Base**: WHO diabetes guidance processed into 267 searchable chunks
- **✅ Vector Database**: TF-IDF embeddings for semantic medical knowledge retrieval
- **✅ MCP Server**: HTTP API bridge between frontend and backend services

### Phase 2: Enhancement ✅
- **✅ Web Frontend**: Modern, responsive chatbot interface
- **✅ Gemini Integration**: Enhanced conversational responses (with fallback)
- **✅ Enhanced Assessment**: Detailed risk categorization and personalized recommendations
- **✅ Complete Testing**: End-to-end system validation

## 📁 Project Structure

```
Diabetes Prediction 29Dec2025/
├── Core Components
│   ├── diabetes_pipeline.py          # Original ML pipeline (untouched)
│   ├── mcp_server.py                # Main API server
│   ├── gemini_service.py            # Gemini API integration
│   ├── enhanced_assessment.py       # Risk assessment & recommendations
│   └── index.html                   # Web frontend
│
├── Data & Models
│   ├── diabetes.csv                 # Original dataset
│   ├── models/                      # Saved ML models
│   │   ├── logistic_regression_pipeline.pkl
│   │   ├── feature_names.json
│   │   └── model_metadata.json
│   └── medical_knowledge/           # RAG knowledge base
│       ├── who_diabetes_guidance_chunks.json
│       └── processing_metadata.json
│
├── Vector Database
│   └── vector_db/                   # Embeddings and search index
│       ├── tfidf_vectorizer.pkl
│       ├── embeddings.npy
│       └── chunks_with_embeddings.json
│
├── Testing & Setup
│   ├── test_endpoints.py            # Basic API tests
│   ├── test_system.py               # Comprehensive system tests
│   ├── save_model.py                # Model extraction utility
│   ├── build_vector_db.py           # Knowledge base setup
│   └── requirements.txt            # Dependencies
│
└── Configuration
    ├── .env.example                 # Environment variables template
    └── guidance-on-global-monitoring-for-diabetes.pdf
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Setup Environment (Optional)
```bash
# Copy and configure environment variables
cp .env.example .env
# Add your GEMINI_API_KEY to .env for enhanced responses
```

### 3. Start the Server
```bash
py mcp_server.py
```

### 4. Open the Chatbot
Open `index.html` in your web browser

## 🧪 Testing

### Basic Tests
```bash
py test_endpoints.py
```

### Comprehensive System Tests
```bash
py test_system.py
```

## 🔧 API Endpoints

### Health Check
```
GET /health
```

### Diabetes Prediction
```
POST /predict
Content-Type: application/json

{
  "Pregnancies": 2,
  "Glucose": 120,
  "BloodPressure": 80,
  "SkinThickness": 20,
  "Insulin": 80,
  "BMI": 25.5,
  "DiabetesPedigreeFunction": 0.5,
  "Age": 35
}
```

### Knowledge Retrieval
```
POST /knowledge
Content-Type: application/json

{
  "query": "diabetes symptoms",
  "top_k": 3
}
```

### Complete Chatbot
```
POST /chatbot
Content-Type: application/json

{
  "user_data": { /* health metrics */ },
  "query": "What should I do about my diabetes risk?"
}
```

## 🎨 Features

### 🤖 Prediction System
- **Logistic Regression Model**: Trained on PIMA Indian Diabetes dataset
- **Risk Categorization**: Low/Medium/High risk with detailed assessment
- **Factor Analysis**: Identifies specific risk factors (glucose, BMI, age, etc.)
- **Confidence Scoring**: Model confidence levels

### 📚 Medical Knowledge (RAG)
- **WHO Guidance**: 267 chunks of authoritative medical information
- **Semantic Search**: TF-IDF vector similarity for relevant knowledge retrieval
- **Evidence-Based**: All information from verified medical sources

### 🧠 Conversational AI
- **Gemini Integration**: Natural, contextual responses (optional)
- **Fallback Mode**: Works without API key using rule-based responses
- **Medical Context**: Understands diabetes terminology and concerns

### 📋 Personalized Recommendations
- **Risk-Specific Advice**: Tailored recommendations based on risk level
- **Lifestyle Guidance**: Diet, exercise, and prevention strategies
- **Doctor Visit Guidance**: Specific questions and tests to discuss
- **Actionable Steps**: Immediate, medium, and long-term recommendations

### 🎨 User Interface
- **Modern Design**: Clean, responsive web interface
- **Real-time Chat**: Interactive conversation with medical assistant
- **Visual Feedback**: Color-coded risk indicators and progress
- **Mobile Friendly**: Works on all device sizes

## 🔒 Safety & Disclaimers

- **Medical Disclaimer**: AI assistant not substitute for professional medical advice
- **Data Privacy**: All health data processed locally, no external storage
- **Evidence-Based**: All medical information from verified WHO sources
- **Professional Referral**: Always recommends consulting healthcare providers

## 📊 Risk Categories

### Low Risk (Non-diabetic)
- Probability: < 30%
- Recommendations: Maintain healthy lifestyle, annual checkups

### Borderline (Pre-diabetic)
- Probability: 30-70%
- Recommendations: Lifestyle modifications, regular monitoring, medical consultation

### High Risk (Diabetic)
- Probability: > 70%
- Recommendations: Immediate medical consultation, comprehensive management plan

## 🔄 System Flow

1. **User Input**: Health metrics + questions
2. **Prediction**: ML model analyzes health data
3. **Risk Assessment**: Enhanced categorization and factor analysis
4. **Knowledge Retrieval**: RAG finds relevant medical information
5. **Response Generation**: Gemini creates contextual, helpful response
6. **Personalization**: Recommendations tailored to user's specific situation

## 🛠️ Technologies Used

- **Backend**: Python, scikit-learn, Flask/HTTP Server
- **ML Model**: Logistic Regression with preprocessing pipeline
- **RAG System**: TF-IDF vectorization, cosine similarity
- **AI Integration**: Google Gemini API (optional)
- **Frontend**: HTML5, CSS3, JavaScript
- **Data Processing**: pandas, numpy, PyPDF2

## 📈 Performance

- **Prediction Speed**: < 1 second
- **Knowledge Retrieval**: < 2 seconds
- **Complete Response**: < 5 seconds (without Gemini), < 10 seconds (with Gemini)
- **Accuracy**: Based on trained model performance
- **Knowledge Coverage**: 267 medical knowledge chunks

## 🎯 Use Cases

1. **Risk Assessment**: Quick diabetes risk evaluation
2. **Medical Education**: Understanding diabetes and prevention
3. **Lifestyle Guidance**: Personalized health recommendations
4. **Doctor Preparation**: Questions and topics for medical consultations
5. **Health Monitoring**: Ongoing risk tracking and management

## 🔄 Future Enhancements

- **Multi-language Support**: Support for multiple languages
- **Additional Models**: Random Forest, ensemble methods
- **Real-time Monitoring**: Integration with health devices
- **Mobile App**: Native mobile application
- **Doctor Portal**: Healthcare provider interface

---

**🏥 This system is designed to assist, not replace, professional medical care. Always consult qualified healthcare providers for medical decisions.**
