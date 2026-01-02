"""
Save Trained Model from Diabetes Pipeline
-----------------------------------------
This script extracts and saves the trained logistic regression model 
from the existing diabetes pipeline for use in the chatbot system.
"""

import os
import pickle
import json
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# Import functions from existing pipeline
import sys
sys.path.append('.')
from diabetes_pipeline import load_data, preprocess_data, split_data, build_pipelines, evaluate_model

# Constants
MODELS_DIR = "models"
RANDOM_STATE = 42

def create_models_directory():
    """Create models directory if it doesn't exist."""
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)
        print(f"Created models directory: {MODELS_DIR}")

def save_model_and_components():
    """
    Train the logistic regression model and save all components needed for predictions.
    Saves:
    - Trained logistic regression pipeline
    - Feature names and order
    - Model metadata
    """
    print("=== Saving Trained Logistic Regression Model ===")
    
    # Create models directory
    create_models_directory()
    
    # Load and preprocess data (same as original pipeline)
    csv_path = "diabetes.csv"
    df = load_data(csv_path)
    df_processed = preprocess_data(df)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df_processed)
    
    # Build pipelines
    feature_names = X_train.columns
    pipelines = build_pipelines(feature_names)
    
    # Get logistic regression pipeline
    log_reg_pipeline = pipelines["Logistic Regression"]
    
    # Train the model
    print("Training logistic regression model...")
    log_reg_pipeline.fit(X_train, y_train)
    
    # Save the complete pipeline
    model_path = os.path.join(MODELS_DIR, "logistic_regression_pipeline.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(log_reg_pipeline, f)
    print(f"Saved model pipeline: {model_path}")
    
    # Save feature names
    feature_names_path = os.path.join(MODELS_DIR, "feature_names.json")
    with open(feature_names_path, 'w') as f:
        json.dump(list(feature_names), f, indent=2)
    print(f"Saved feature names: {feature_names_path}")
    
    # Save model metadata
    metadata = {
        "model_type": "Logistic Regression",
        "training_date": datetime.now().isoformat(),
        "random_state": RANDOM_STATE,
        "n_features": len(feature_names),
        "feature_names": list(feature_names),
        "target_column": "Outcome",
        "training_data_shape": {
            "train": X_train.shape,
            "validation": X_val.shape, 
            "test": X_test.shape
        },
        "preprocessing_steps": [
            "median_imputation",
            "standard_scaling"
        ]
    }
    
    metadata_path = os.path.join(MODELS_DIR, "model_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved model metadata: {metadata_path}")
    
    # Test model loading to ensure it works
    print("\n=== Testing Model Loading ===")
    with open(model_path, 'rb') as f:
        loaded_pipeline = pickle.load(f)
    
    # Make a test prediction
    test_sample = X_test.iloc[:1]  # Take first test sample
    prediction = loaded_pipeline.predict(test_sample)[0]
    probability = loaded_pipeline.predict_proba(test_sample)[0][1]
    
    print(f"Test prediction: {prediction}")
    print(f"Test probability: {probability:.4f}")
    print("Model loading and prediction test: SUCCESS")
    
    return log_reg_pipeline, metadata

def main():
    """Main function to save the trained model."""
    try:
        model, metadata = save_model_and_components()
        print("\n=== Model Saving Completed Successfully ===")
        print(f"Model saved with {metadata['n_features']} features")
        print("Ready for chatbot integration!")
        
    except Exception as e:
        print(f"Error saving model: {str(e)}")
        raise

if __name__ == "__main__":
    main()
