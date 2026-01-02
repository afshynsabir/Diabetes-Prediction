"""
Test MCP Server Endpoints
------------------------
Simple Python script to test all MCP server endpoints.
"""

import requests
import json

BASE_URL = "http://localhost:8080"

def test_health():
    """Test health endpoint."""
    print("=== Testing Health Endpoint ===")
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return True
    except Exception as e:
        print(f"Error: {str(e)}")
        return False

def test_prediction():
    """Test prediction endpoint."""
    print("\n=== Testing Prediction Endpoint ===")
    test_data = {
        "Pregnancies": 2,
        "Glucose": 120,
        "BloodPressure": 70,
        "SkinThickness": 20,
        "Insulin": 80,
        "BMI": 25.5,
        "DiabetesPedigreeFunction": 0.5,
        "Age": 35
    }
    
    try:
        response = requests.post(f"{BASE_URL}/predict", json=test_data)
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return True
    except Exception as e:
        print(f"Error: {str(e)}")
        return False

def test_knowledge():
    """Test knowledge endpoint."""
    print("\n=== Testing Knowledge Endpoint ===")
    test_data = {
        "query": "diabetes symptoms",
        "top_k": 3
    }
    
    try:
        response = requests.post(f"{BASE_URL}/knowledge", json=test_data)
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return True
    except Exception as e:
        print(f"Error: {str(e)}")
        return False

def test_chatbot():
    """Test combined chatbot endpoint."""
    print("\n=== Testing Chatbot Endpoint ===")
    test_data = {
        "user_data": {
            "Pregnancies": 1,
            "Glucose": 140,
            "BloodPressure": 80,
            "SkinThickness": 30,
            "Insulin": 100,
            "BMI": 28.0,
            "DiabetesPedigreeFunction": 0.6,
            "Age": 40
        },
        "query": "diabetes prevention"
    }
    
    try:
        response = requests.post(f"{BASE_URL}/chatbot", json=test_data)
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return True
    except Exception as e:
        print(f"Error: {str(e)}")
        return False

def main():
    """Run all tests."""
    print("=== MCP Server Endpoint Tests ===")
    print(f"Testing server at: {BASE_URL}")
    
    results = []
    results.append(test_health())
    results.append(test_prediction())
    results.append(test_knowledge())
    results.append(test_chatbot())
    
    print(f"\n=== Test Summary ===")
    print(f"Tests passed: {sum(results)}/{len(results)}")
    
    if all(results):
        print("✅ All tests passed! Server is ready for frontend integration.")
    else:
        print("❌ Some tests failed. Check server status.")

if __name__ == "__main__":
    main()
