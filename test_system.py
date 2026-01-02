"""
End-to-End System Test
-----------------------
Comprehensive test of the complete diabetes prediction chatbot system.
"""

import requests
import json
import time
from datetime import datetime

# Test configuration
API_BASE = "http://localhost:8080"

class SystemTester:
    """Comprehensive system testing class."""
    
    def __init__(self):
        self.test_results = []
        self.start_time = datetime.now()
    
    def log_test(self, test_name: str, success: bool, details: str = ""):
        """Log test result."""
        result = {
            "test_name": test_name,
            "success": success,
            "details": details,
            "timestamp": datetime.now().isoformat()
        }
        self.test_results.append(result)
        
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}")
        if details:
            print(f"    {details}")
    
    def test_health_endpoint(self):
        """Test health check endpoint."""
        try:
            response = requests.get(f"{API_BASE}/health", timeout=5)
            success = response.status_code == 200
            
            if success:
                data = response.json()
                details = f"Services: {data.get('services', {})}"
            else:
                details = f"Status code: {response.status_code}"
            
            self.log_test("Health Endpoint", success, details)
            return success
            
        except Exception as e:
            self.log_test("Health Endpoint", False, f"Exception: {str(e)}")
            return False
    
    def test_basic_prediction(self):
        """Test basic prediction functionality."""
        test_data = {
            "Pregnancies": 2,
            "Glucose": 120,
            "BloodPressure": 80,
            "SkinThickness": 20,
            "Insulin": 80,
            "BMI": 25.5,
            "DiabetesPedigreeFunction": 0.5,
            "Age": 35
        }
        
        try:
            response = requests.post(f"{API_BASE}/predict", json=test_data, timeout=10)
            success = response.status_code == 200
            
            if success:
                data = response.json()
                if data.get("success"):
                    prediction = data.get("prediction", {})
                    basic = prediction.get("basic_prediction", {})
                    enhanced = prediction.get("enhanced_risk_assessment", {})
                    
                    details = f"Risk: {enhanced.get('primary_category', 'Unknown')}, " \
                            f"Prob: {basic.get('probability', 0):.3f}"
                else:
                    success = False
                    details = f"API error: {data.get('error', 'Unknown')}"
            else:
                details = f"Status code: {response.status_code}"
            
            self.log_test("Basic Prediction", success, details)
            return success
            
        except Exception as e:
            self.log_test("Basic Prediction", False, f"Exception: {str(e)}")
            return False
    
    def test_knowledge_retrieval(self):
        """Test RAG knowledge retrieval."""
        test_data = {
            "query": "diabetes prevention strategies",
            "top_k": 3
        }
        
        try:
            response = requests.post(f"{API_BASE}/knowledge", json=test_data, timeout=10)
            success = response.status_code == 200
            
            if success:
                data = response.json()
                if data.get("success"):
                    results = data.get("results", [])
                    details = f"Retrieved {len(results)} knowledge chunks"
                else:
                    success = False
                    details = f"API error: {data.get('error', 'Unknown')}"
            else:
                details = f"Status code: {response.status_code}"
            
            self.log_test("Knowledge Retrieval", success, details)
            return success
            
        except Exception as e:
            self.log_test("Knowledge Retrieval", False, f"Exception: {str(e)}")
            return False
    
    def test_enhanced_chatbot(self):
        """Test complete chatbot functionality."""
        test_data = {
            "user_data": {
                "Pregnancies": 1,
                "Glucose": 140,
                "BloodPressure": 85,
                "SkinThickness": 30,
                "Insulin": 100,
                "BMI": 28.0,
                "DiabetesPedigreeFunction": 0.6,
                "Age": 40
            },
            "query": "What should I do about my diabetes risk?"
        }
        
        try:
            response = requests.post(f"{API_BASE}/chatbot", json=test_data, timeout=15)
            success = response.status_code == 200
            
            if success:
                data = response.json()
                if data.get("success"):
                    prediction = data.get("prediction")
                    knowledge = data.get("knowledge", [])
                    enhanced = data.get("enhanced_response", {})
                    
                    details = f"Prediction: {prediction.get('enhanced_risk_assessment', {}).get('primary_category', 'Unknown')}, " \
                            f"Knowledge: {len(knowledge)} chunks, " \
                            f"Enhanced: {'Yes' if enhanced.get('success') else 'No'}"
                else:
                    success = False
                    details = f"API error: {data.get('error', 'Unknown')}"
            else:
                details = f"Status code: {response.status_code}"
            
            self.log_test("Enhanced Chatbot", success, details)
            return success
            
        except Exception as e:
            self.log_test("Enhanced Chatbot", False, f"Exception: {str(e)}")
            return False
    
    def test_risk_categories(self):
        """Test different risk categories."""
        test_cases = [
            {
                "name": "Low Risk Test",
                "data": {
                    "Pregnancies": 0, "Glucose": 80, "BloodPressure": 70,
                    "SkinThickness": 10, "Insulin": 50, "BMI": 22.0,
                    "DiabetesPedigreeFunction": 0.2, "Age": 25
                }
            },
            {
                "name": "High Risk Test", 
                "data": {
                    "Pregnancies": 5, "Glucose": 180, "BloodPressure": 90,
                    "SkinThickness": 40, "Insulin": 200, "BMI": 35.0,
                    "DiabetesPedigreeFunction": 1.5, "Age": 55
                }
            }
        ]
        
        all_success = True
        
        for test_case in test_cases:
            try:
                response = requests.post(f"{API_BASE}/predict", json=test_case["data"], timeout=10)
                success = response.status_code == 200
                
                if success:
                    data = response.json()
                    if data.get("success"):
                        prediction = data.get("prediction", {})
                        enhanced = prediction.get("enhanced_risk_assessment", {})
                        risk_category = enhanced.get("primary_category", "Unknown")
                        details = f"Risk: {risk_category}"
                    else:
                        success = False
                        details = f"API error: {data.get('error', 'Unknown')}"
                else:
                    details = f"Status code: {response.status_code}"
                    success = False
                
                self.log_test(test_case["name"], success, details)
                all_success = all_success and success
                
            except Exception as e:
                self.log_test(test_case["name"], False, f"Exception: {str(e)}")
                all_success = False
        
        return all_success
    
    def test_recommendations_system(self):
        """Test personalized recommendations generation."""
        test_data = {
            "Pregnancies": 3,
            "Glucose": 160,
            "BloodPressure": 88,
            "SkinThickness": 35,
            "Insulin": 150,
            "BMI": 31.5,
            "DiabetesPedigreeFunction": 0.9,
            "Age": 48
        }
        
        try:
            response = requests.post(f"{API_BASE}/predict", json=test_data, timeout=10)
            success = response.status_code == 200
            
            if success:
                data = response.json()
                if data.get("success"):
                    prediction = data.get("prediction", {})
                    recommendations = prediction.get("personalized_recommendations", {})
                    doctor_guidance = prediction.get("doctor_visit_guidance", {})
                    
                    rec_count = sum(len(recs) for recs in recommendations.values() if isinstance(recs, list))
                    guidance_items = len(doctor_guidance)
                    
                    details = f"Recommendations: {rec_count} items, Doctor guidance: {guidance_items} items"
                else:
                    success = False
                    details = f"API error: {data.get('error', 'Unknown')}"
            else:
                details = f"Status code: {response.status_code}"
            
            self.log_test("Recommendations System", success, details)
            return success
            
        except Exception as e:
            self.log_test("Recommendations System", False, f"Exception: {str(e)}")
            return False
    
    def test_system_performance(self):
        """Test system response times."""
        test_data = {
            "user_data": {
                "Pregnancies": 2, "Glucose": 120, "BloodPressure": 80,
                "SkinThickness": 20, "Insulin": 80, "BMI": 25.5,
                "DiabetesPedigreeFunction": 0.5, "Age": 35
            },
            "query": "What are diabetes symptoms?"
        }
        
        try:
            start_time = time.time()
            response = requests.post(f"{API_BASE}/chatbot", json=test_data, timeout=15)
            response_time = time.time() - start_time
            
            success = response.status_code == 200 and response_time < 10.0  # Under 10 seconds
            
            details = f"Response time: {response_time:.2f} seconds"
            
            self.log_test("System Performance", success, details)
            return success
            
        except Exception as e:
            self.log_test("System Performance", False, f"Exception: {str(e)}")
            return False
    
    def run_all_tests(self):
        """Run comprehensive system tests."""
        print("🧪 Starting Comprehensive System Tests")
        print(f"📅 Test started: {self.start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 50)
        
        # Run all tests
        tests = [
            self.test_health_endpoint,
            self.test_basic_prediction,
            self.test_knowledge_retrieval,
            self.test_enhanced_chatbot,
            self.test_risk_categories,
            self.test_recommendations_system,
            self.test_system_performance
        ]
        
        passed = 0
        total = len(tests)
        
        for test_func in tests:
            if test_func():
                passed += 1
            time.sleep(1)  # Brief pause between tests
        
        # Generate summary
        end_time = datetime.now()
        duration = end_time - self.start_time
        
        print("=" * 50)
        print("📊 TEST SUMMARY")
        print(f"✅ Passed: {passed}/{total}")
        print(f"❌ Failed: {total - passed}/{total}")
        print(f"⏱️  Duration: {duration.total_seconds():.2f} seconds")
        print(f"🏆 Success Rate: {(passed/total)*100:.1f}%")
        
        if passed == total:
            print("\n🎉 ALL TESTS PASSED! System is ready for production!")
        else:
            print(f"\n⚠️  {total - passed} tests failed. Please review and fix issues.")
        
        # Save test results
        self.save_test_results()
        
        return passed == total
    
    def save_test_results(self):
        """Save test results to file."""
        results_data = {
            "test_summary": {
                "start_time": self.start_time.isoformat(),
                "total_tests": len(self.test_results),
                "passed_tests": sum(1 for r in self.test_results if r["success"]),
                "failed_tests": sum(1 for r in self.test_results if not r["success"])
            },
            "test_results": self.test_results
        }
        
        with open("test_results.json", "w") as f:
            json.dump(results_data, f, indent=2)
        
        print(f"\n📁 Test results saved to: test_results.json")

def main():
    """Run the complete system test."""
    tester = SystemTester()
    success = tester.run_all_tests()
    
    if success:
        print("\n🚀 System is ready for use!")
        print("📝 To start the chatbot:")
        print("   1. Run: py mcp_server.py")
        print("   2. Open: index.html in your browser")
    else:
        print("\n🔧 Please fix the failed tests before using the system.")
    
    return success

if __name__ == "__main__":
    main()
