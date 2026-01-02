"""
Enhanced Risk Assessment and Recommendations
-------------------------------------------
Provides detailed risk categorization and personalized recommendations
based on diabetes prediction results and user profile.
"""

from typing import Dict, List, Any
from datetime import datetime

class DiabetesRiskAssessment:
    """Enhanced risk assessment with personalized recommendations."""
    
    def __init__(self):
        self.risk_thresholds = {
            "low_risk": 0.3,
            "pre_diabetic": 0.7,
            "high_risk": 1.0
        }
        
        self.recommendation_categories = {
            "lifestyle": ["diet", "exercise", "weight_management", "stress_reduction"],
            "medical": ["regular_checkups", "blood_sugar_monitoring", "medication_adherence"],
            "prevention": ["risk_factor_control", "early_detection", "education"]
        }
    
    def assess_risk_category(self, prediction_result: Dict, user_data: Dict) -> Dict[str, Any]:
        """
        Enhanced risk assessment with detailed categorization.
        
        Parameters:
        -----------
        prediction_result : dict
            Basic prediction results
        user_data : dict
            User's health metrics
            
        Returns:
        --------
        risk_assessment : dict
            Detailed risk assessment with categories and factors
        """
        probability = prediction_result.get('probability', 0)
        
        # Determine primary risk category
        if probability < self.risk_thresholds["low_risk"]:
            primary_category = "Low Risk (Non-diabetic)"
            risk_level = "low"
            urgency = "routine"
        elif probability < self.risk_thresholds["pre_diabetic"]:
            primary_category = "Borderline (Pre-diabetic)"
            risk_level = "moderate"
            urgency = "soon"
        else:
            primary_category = "High Risk (Diabetic)"
            risk_level = "high"
            urgency = "immediate"
        
        # Analyze contributing factors
        risk_factors = self._analyze_risk_factors(user_data, probability)
        
        # Calculate sub-risk scores
        sub_risks = self._calculate_sub_risks(user_data)
        
        return {
            "primary_category": primary_category,
            "risk_level": risk_level,
            "urgency": urgency,
            "probability_score": probability,
            "confidence_level": prediction_result.get('confidence', 'Medium'),
            "risk_factors": risk_factors,
            "sub_risk_scores": sub_risks,
            "assessment_date": datetime.now().isoformat()
        }
    
    def _analyze_risk_factors(self, user_data: Dict, probability: float) -> List[Dict]:
        """Analyze specific risk factors from user data."""
        factors = []
        
        # Glucose analysis
        glucose = user_data.get('Glucose', 0)
        if glucose > 126:
            factors.append({
                "factor": "High Blood Glucose",
                "value": glucose,
                "status": "elevated",
                "impact": "high",
                "description": "Fasting glucose above 126 mg/dL indicates diabetes risk"
            })
        elif glucose > 100:
            factors.append({
                "factor": "Elevated Blood Glucose",
                "value": glucose,
                "status": "borderline",
                "impact": "moderate",
                "description": "Fasting glucose 100-126 mg/dL indicates pre-diabetes"
            })
        
        # BMI analysis
        bmi = user_data.get('BMI', 0)
        if bmi > 30:
            factors.append({
                "factor": "Obesity",
                "value": bmi,
                "status": "elevated",
                "impact": "high",
                "description": "BMI above 30 significantly increases diabetes risk"
            })
        elif bmi > 25:
            factors.append({
                "factor": "Overweight",
                "value": bmi,
                "status": "borderline",
                "impact": "moderate",
                "description": "BMI 25-30 increases diabetes risk"
            })
        
        # Age analysis
        age = user_data.get('Age', 0)
        if age > 45:
            factors.append({
                "factor": "Age Risk",
                "value": age,
                "status": "elevated",
                "impact": "moderate",
                "description": "Age over 45 increases diabetes risk"
            })
        
        # Blood pressure analysis
        bp = user_data.get('BloodPressure', 0)
        if bp > 140:
            factors.append({
                "factor": "High Blood Pressure",
                "value": bp,
                "status": "elevated",
                "impact": "moderate",
                "description": "High blood pressure is associated with diabetes risk"
            })
        
        # Family history (Diabetes Pedigree Function)
        dpf = user_data.get('DiabetesPedigreeFunction', 0)
        if dpf > 1.0:
            factors.append({
                "factor": "Genetic Predisposition",
                "value": dpf,
                "status": "elevated",
                "impact": "moderate",
                "description": "Family history increases diabetes risk"
            })
        
        return factors
    
    def _calculate_sub_risks(self, user_data: Dict) -> Dict[str, float]:
        """Calculate sub-risk scores for different categories."""
        sub_risks = {}
        
        # Metabolic risk
        glucose = user_data.get('Glucose', 0)
        bmi = user_data.get('BMI', 0)
        metabolic_score = 0
        if glucose > 100: metabolic_score += 0.3
        if glucose > 126: metabolic_score += 0.4
        if bmi > 25: metabolic_score += 0.2
        if bmi > 30: metabolic_score += 0.3
        sub_risks["metabolic"] = min(metabolic_score, 1.0)
        
        # Lifestyle risk
        age = user_data.get('Age', 0)
        lifestyle_score = 0
        if age > 45: lifestyle_score += 0.2
        if age > 65: lifestyle_score += 0.3
        sub_risks["lifestyle"] = min(lifestyle_score, 1.0)
        
        # Genetic risk
        dpf = user_data.get('DiabetesPedigreeFunction', 0)
        genetic_score = min(dpf / 2.0, 1.0)  # Normalize to 0-1
        sub_risks["genetic"] = genetic_score
        
        return sub_risks
    
    def generate_personalized_recommendations(self, risk_assessment: Dict, user_data: Dict) -> Dict[str, Any]:
        """
        Generate personalized recommendations based on risk assessment.
        
        Parameters:
        -----------
        risk_assessment : dict
            Detailed risk assessment
        user_data : dict
            User's health metrics
            
        Returns:
        --------
        recommendations : dict
            Personalized recommendations by category
        """
        risk_level = risk_assessment["risk_level"]
        risk_factors = risk_assessment["risk_factors"]
        
        recommendations = {
            "immediate_actions": [],
            "lifestyle_changes": [],
            "medical_consultation": [],
            "monitoring": [],
            "prevention": [],
            "priority_level": risk_level
        }
        
        # Immediate actions based on risk level
        if risk_level == "high":
            recommendations["immediate_actions"].extend([
                "Schedule an appointment with a healthcare provider within 1-2 weeks",
                "Begin daily blood glucose monitoring if possible",
                "Reduce sugar and refined carbohydrate intake immediately",
                "Increase physical activity to 30 minutes daily"
            ])
        elif risk_level == "moderate":
            recommendations["immediate_actions"].extend([
                "Schedule a routine checkup within 1-2 months",
                "Start tracking diet and physical activity",
                "Reduce portion sizes and sugar intake",
                "Aim for 150 minutes of moderate exercise per week"
            ])
        else:
            recommendations["immediate_actions"].extend([
                "Maintain current healthy habits",
                "Schedule annual health checkups",
                "Continue regular physical activity",
                "Maintain balanced diet"
            ])
        
        # Lifestyle changes based on specific factors
        for factor in risk_factors:
            if "BMI" in factor["factor"] or "Obesity" in factor["factor"]:
                recommendations["lifestyle_changes"].extend([
                    "Focus on weight management through calorie control",
                    "Increase protein and fiber intake for satiety",
                    "Consider consulting a nutritionist for personalized diet plan"
                ])
            
            if "Glucose" in factor["factor"]:
                recommendations["lifestyle_changes"].extend([
                    "Follow a low-glycemic index diet",
                    "Avoid sugary beverages and processed foods",
                    "Eat smaller, more frequent meals"
                ])
            
            if "Blood Pressure" in factor["factor"]:
                recommendations["lifestyle_changes"].extend([
                    "Reduce sodium intake to less than 2,300mg per day",
                    "Include potassium-rich foods in diet",
                    "Practice stress reduction techniques"
                ])
        
        # Medical consultation recommendations
        if risk_level == "high":
            recommendations["medical_consultation"].extend([
                "Discuss comprehensive diabetes screening with your doctor",
                "Ask about HbA1c testing for long-term glucose control",
                "Inquire about medication options if lifestyle changes aren't sufficient"
            ])
        elif risk_level == "moderate":
            recommendations["medical_consultation"].extend([
                "Discuss pre-diabetes management strategies",
                "Ask about frequency of diabetes screening",
                "Inquire about referral to diabetes education programs"
            ])
        
        # Monitoring recommendations
        if risk_level in ["high", "moderate"]:
            recommendations["monitoring"].extend([
                "Monitor fasting blood glucose levels regularly",
                "Track weight weekly",
                "Keep a food and activity diary",
                "Monitor blood pressure if it was elevated"
            ])
        
        # Prevention strategies
        recommendations["prevention"].extend([
            "Stay hydrated with water instead of sugary drinks",
            "Get 7-8 hours of quality sleep per night",
            "Manage stress through meditation, yoga, or hobbies",
            "Quit smoking if you smoke",
            "Limit alcohol consumption"
        ])
        
        # Remove duplicates and limit recommendations
        for category in recommendations:
            recommendations[category] = list(set(recommendations[category]))[:5]
        
        return recommendations
    
    def generate_doctor_visit_guidance(self, risk_assessment: Dict) -> Dict[str, Any]:
        """
        Generate specific guidance for doctor visits.
        
        Parameters:
        -----------
        risk_assessment : dict
            Detailed risk assessment
            
        Returns:
        --------
        doctor_guidance : dict
            Specific guidance for medical consultations
        """
        risk_level = risk_assessment["risk_level"]
        urgency = risk_assessment["urgency"]
        
        guidance = {
            "visit_timing": "",
            "questions_to_ask": [],
            "tests_to_discuss": [],
            "symptoms_to_report": [],
            "preparation_tips": []
        }
        
        # Visit timing
        if urgency == "immediate":
            guidance["visit_timing"] = "Schedule within 1-2 weeks"
        elif urgency == "soon":
            guidance["visit_timing"] = "Schedule within 1-2 months"
        else:
            guidance["visit_timing"] = "Schedule routine annual visit"
        
        # Questions to ask
        guidance["questions_to_ask"] = [
            "Based on my risk factors, what is my likelihood of developing diabetes?",
            "What lifestyle changes would be most beneficial for me?",
            "How often should I be screened for diabetes?",
            "Are there any medications that could help prevent diabetes?",
            "What symptoms should I watch for that require immediate attention?"
        ]
        
        # Tests to discuss
        if risk_level in ["high", "moderate"]:
            guidance["tests_to_discuss"] = [
                "HbA1c test for 3-month glucose average",
                "Fasting blood glucose test",
                "Oral glucose tolerance test",
                "Lipid panel for cholesterol",
                "Kidney function tests"
            ]
        else:
            guidance["tests_to_discuss"] = [
                "Routine fasting blood glucose",
                "Annual physical exam"
            ]
        
        # Symptoms to report
        guidance["symptoms_to_report"] = [
            "Increased thirst or frequent urination",
            "Unexplained weight loss",
            "Extreme fatigue or irritability",
            "Blurred vision",
            "Slow-healing sores or frequent infections"
        ]
        
        # Preparation tips
        guidance["preparation_tips"] = [
            "Bring a list of all medications and supplements",
            "Write down your family health history",
            "Prepare a list of questions in advance",
            "Bring recent lab results if available",
            "Consider bringing a family member for support"
        ]
        
        return guidance

# Global risk assessment instance
risk_assessor = DiabetesRiskAssessment()

def enhance_prediction_result(prediction_result: Dict, user_data: Dict) -> Dict[str, Any]:
    """
    Enhance basic prediction result with detailed risk assessment.
    
    Parameters:
    -----------
    prediction_result : dict
        Basic prediction from model
    user_data : dict
        User's health metrics
        
    Returns:
    --------
    enhanced_result : dict
        Enhanced prediction with risk assessment and recommendations
    """
    # Get detailed risk assessment
    risk_assessment = risk_assessor.assess_risk_category(prediction_result, user_data)
    
    # Generate personalized recommendations
    recommendations = risk_assessor.generate_personalized_recommendations(risk_assessment, user_data)
    
    # Generate doctor visit guidance
    doctor_guidance = risk_assessor.generate_doctor_visit_guidance(risk_assessment)
    
    return {
        "basic_prediction": prediction_result,
        "enhanced_risk_assessment": risk_assessment,
        "personalized_recommendations": recommendations,
        "doctor_visit_guidance": doctor_guidance,
        "enhancement_timestamp": datetime.now().isoformat()
    }

if __name__ == "__main__":
    # Test the enhanced assessment
    test_prediction = {
        "prediction": 1,
        "probability": 0.65,
        "confidence": "High"
    }
    
    test_user_data = {
        "Pregnancies": 2,
        "Glucose": 140,
        "BloodPressure": 85,
        "SkinThickness": 30,
        "Insulin": 150,
        "BMI": 32.5,
        "DiabetesPedigreeFunction": 0.8,
        "Age": 45
    }
    
    enhanced = enhance_prediction_result(test_prediction, test_user_data)
    import json
    print(json.dumps(enhanced, indent=2))
