"""
Diabetes Prediction Pipeline using the PIMA Indian Diabetes Dataset
-------------------------------------------------------------------
This script performs end-to-end ML:
1. Data loading
2. Exploratory Data Analysis (EDA)
3. Data preprocessing (missing values, scaling)
4. Train/validation/test splitting (70/10/20, stratified)
5. Model training: Logistic Regression & Random Forest (with sklearn Pipelines)
6. Evaluation: log loss, accuracy, precision, recall, F1, confusion matrix, report
7. Model comparison
8. Random Forest feature importance

Requirements:
- pandas, numpy, matplotlib, seaborn, scikit-learn

Run:
    python diabetes_pipeline.py
"""

import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
# Set matplotlib to use non-interactive backend (no GUI needed for saving files)
import matplotlib
matplotlib.use('Agg')  # Must be set before importing pyplot
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    log_loss,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


RANDOM_STATE = 42  # Global random state for reproducibility
OUTPUT_DIR = "output_plots"  # Directory to save all plots and metrics


def create_output_dir(output_dir: str = OUTPUT_DIR) -> str:
    """
    Create output directory if it doesn't exist.
    
    Parameters
    ----------
    output_dir : str
        Path to output directory.
        
    Returns
    -------
    output_dir : str
        Path to output directory (created if needed).
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")
    return output_dir


def save_table_as_image(df: pd.DataFrame, filename: str, title: str = "", output_dir: str = OUTPUT_DIR) -> None:
    """
    Save a pandas DataFrame as a PNG image.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save as image.
    filename : str
        Output filename (without extension).
    title : str
        Title for the table.
    output_dir : str
        Directory to save the image.
    """
    fig, ax = plt.subplots(figsize=(12, max(6, len(df) * 0.5 + 2)))
    ax.axis('tight')
    ax.axis('off')
    
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        rowLabels=df.index if isinstance(df.index, pd.MultiIndex) else None,
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style the header
    for i in range(len(df.columns)):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    if title:
        plt.title(title, fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, f"{filename}.png")
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def load_data(csv_path: str) -> pd.DataFrame:
    """
    Load the PIMA Indian Diabetes dataset from a CSV file.

    Parameters
    ----------
    csv_path : str
        Path to the CSV file.

    Returns
    -------
    df : pd.DataFrame
        Loaded dataset.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV file not found at path: {csv_path}")

    df = pd.read_csv(csv_path)
    print("=== Data Loaded Successfully ===")
    print(f"Shape: {df.shape}")
    print("\nFirst 5 rows:")
    print(df.head())
    return df


def perform_eda(df: pd.DataFrame, output_dir: str = OUTPUT_DIR) -> None:
    """
    Perform Exploratory Data Analysis:
    - Dataset info and dtypes
    - Missing values
    - Summary statistics
    - Class distribution
    - Visualizations: countplot, histograms, boxplots, correlation heatmap
    
    All plots are saved as PNG files in the output directory.
    """
    print("\n=== EDA: Basic Information ===")
    print(df.info())

    print("\n=== EDA: Missing Values (Raw) ===")
    print(df.isnull().sum())

    print("\n=== EDA: Summary Statistics ===")
    print(df.describe())

    # Class distribution of Outcome
    print("\n=== EDA: Class Distribution (Outcome) ===")
    print(df["Outcome"].value_counts(normalize=True).rename("proportion"))

    # Set global plotting style
    sns.set(style="whitegrid")

    # Count plot of Outcome
    plt.figure(figsize=(6, 4))
    sns.countplot(x="Outcome", data=df, hue="Outcome", palette="viridis", legend=False)
    plt.title("Class Distribution of Outcome")
    plt.xlabel("Outcome (0 = No Diabetes, 1 = Diabetes)")
    plt.ylabel("Count")
    plt.tight_layout()
    filepath = os.path.join(output_dir, "01_class_distribution.png")
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")

    # Histograms for all numerical features
    num_cols = df.drop(columns=["Outcome"]).columns
    df[num_cols].hist(figsize=(12, 10), bins=20, edgecolor="black")
    plt.suptitle("Histograms of Numerical Features", y=1.02)
    plt.tight_layout()
    filepath = os.path.join(output_dir, "02_histograms_numerical_features.png")
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")

    # Boxplots to detect outliers
    plt.figure(figsize=(12, 8))
    for idx, col in enumerate(num_cols, 1):
        plt.subplot(3, 3, idx)
        sns.boxplot(y=df[col], color="skyblue")
        plt.title(f"Boxplot of {col}")
    plt.tight_layout()
    filepath = os.path.join(output_dir, "03_boxplots_outliers.png")
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")

    # Correlation heatmap
    plt.figure(figsize=(10, 8))
    corr = df.corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    filepath = os.path.join(output_dir, "04_correlation_heatmap.png")
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace zero values in selected columns with NaN.

    Columns treated as having missing values when zero:
    - Glucose, BloodPressure, SkinThickness, Insulin, BMI

    Parameters
    ----------
    df : pd.DataFrame
        Original dataframe.

    Returns
    -------
    df_processed : pd.DataFrame
        Dataframe with zeros replaced by NaN in specified columns.
    """
    df_processed = df.copy()

    zero_as_missing_cols = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
    ]

    # Replace zero with NaN for specified columns
    df_processed[zero_as_missing_cols] = df_processed[zero_as_missing_cols].replace(
        0, np.nan
    )

    print("\n=== Preprocessing: Zero Values Replaced with NaN ===")
    print(df_processed[zero_as_missing_cols].isnull().sum())

    return df_processed


def split_data(
    df: pd.DataFrame, target_col: str = "Outcome"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Split data into train (70%), validation (10%), and test (20%) sets.
    Stratified based on the target column.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed dataframe.
    target_col : str
        Name of the target column.

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # First split off the test set (20% of total)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Now split X_temp (80% of total) into train (70%) and val (10%)
    # Within X_temp, validation size should be 10 / (70 + 10) = 0.125
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=0.125,
        stratify=y_temp,
        random_state=RANDOM_STATE,
    )

    print("\n=== Data Splitting ===")
    print(f"Train shape: {X_train.shape}, {y_train.shape}")
    print(f"Validation shape: {X_val.shape}, {y_val.shape}")
    print(f"Test shape: {X_test.shape}, {y_test.shape}")

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_pipelines(feature_names: pd.Index) -> Dict[str, Pipeline]:
    """
    Build sklearn Pipelines for Logistic Regression and Random Forest.
    Each pipeline includes:
    - Median imputation for missing values
    - Standard scaling
    - Classifier

    Parameters
    ----------
    feature_names : pd.Index
        Names of the feature columns (used only for reference).

    Returns
    -------
    pipelines : dict
        Dictionary mapping model name to sklearn Pipeline.
    """
    # All features are numeric in this dataset
    numeric_features = list(feature_names)

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
        ]
    )

    # Logistic Regression (baseline model)
    log_reg_clf = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )

    log_reg_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("classifier", log_reg_clf),
        ]
    )

    # Random Forest (primary model)
    rf_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    rf_pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("classifier", rf_clf),
        ]
    )

    pipelines = {
        "Logistic Regression": log_reg_pipeline,
        "Random Forest": rf_pipeline,
    }

    return pipelines


def evaluate_model(
    model: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "",
    output_dir: str = OUTPUT_DIR,
) -> Dict[str, Dict[str, float]]:
    """
    Fit a model and evaluate it on train, validation, and test sets.

    Metrics:
    - log_loss
    - accuracy
    - precision
    - recall
    - f1_score

    Additionally prints confusion matrix and classification report
    for validation and test sets.

    Returns
    -------
    results : dict
        Nested dictionary with metrics for train/val/test.
    """
    print(f"\n=== Training {model.named_steps['classifier'].__class__.__name__} ===")
    model.fit(X_train, y_train)

    results: Dict[str, Dict[str, float]] = {}

    def compute_metrics(
        X: pd.DataFrame, y_true: pd.Series, split_name: str
    ) -> Dict[str, float]:
        """Helper to compute metrics for a given split."""
        # Predicted probabilities for positive class (needed for log loss)
        y_proba = model.predict_proba(X)[:, 1]
        y_pred = model.predict(X)

        metrics = {
            "log_loss": log_loss(y_true, y_proba),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1_score": f1_score(y_true, y_pred, zero_division=0),
        }

        if split_name in {"Validation", "Test"}:
            print(f"\n--- {split_name} Confusion Matrix ---")
            cm = confusion_matrix(y_true, y_pred)
            print(cm)
            
            # Save confusion matrix as image
            plt.figure(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
            plt.title(f'{model_name} - {split_name} Confusion Matrix')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.tight_layout()
            safe_model_name = model_name.replace(" ", "_").lower()
            safe_split_name = split_name.lower()
            filepath = os.path.join(output_dir, f"{safe_model_name}_{safe_split_name}_confusion_matrix.png")
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Saved: {filepath}")
            
            print(f"\n--- {split_name} Classification Report ---")
            report = classification_report(y_true, y_pred, digits=4, output_dict=True)
            print(classification_report(y_true, y_pred, digits=4))
            
            # Save classification report as image
            report_df = pd.DataFrame(report).transpose()
            save_table_as_image(
                report_df.round(4),
                f"{safe_model_name}_{safe_split_name}_classification_report",
                f"{model_name} - {split_name} Classification Report",
                output_dir
            )

        return metrics

    results["train"] = compute_metrics(X_train, y_train, "Train")
    results["validation"] = compute_metrics(X_val, y_val, "Validation")
    results["test"] = compute_metrics(X_test, y_test, "Test")

    return results


def compare_models(all_results: Dict[str, Dict[str, Dict[str, float]]], output_dir: str = OUTPUT_DIR) -> pd.DataFrame:
    """
    Compare Logistic Regression and Random Forest results in tabular form.
    Saves comparison table as PNG image.

    Parameters
    ----------
    all_results : dict
        Nested dictionary: model -> split -> metric -> value
    output_dir : str
        Directory to save the comparison table image.

    Returns
    -------
    comparison_df : pd.DataFrame
        Table with multi-index (model, split) and metrics as columns.
    """
    rows = []
    for model_name, splits in all_results.items():
        for split_name, metrics in splits.items():
            row = {"Model": model_name, "Split": split_name}
            row.update(metrics)
            rows.append(row)

    comparison_df = pd.DataFrame(rows)
    comparison_df = comparison_df.set_index(["Model", "Split"])

    print("\n=== Model Comparison (Log Loss & Metrics) ===")
    print(comparison_df)
    
    # Save comparison table as image
    save_table_as_image(
        comparison_df.round(4),
        "05_model_comparison",
        "Model Comparison: Log Loss & Metrics",
        output_dir
    )

    return comparison_df


def plot_model_comparison(
    all_results: Dict[str, Dict[str, Dict[str, float]]],
    best_model_name: str,
    output_dir: str = OUTPUT_DIR
) -> None:
    """
    Create a comprehensive comparison plot showing Logistic Regression vs Random Forest.
    Visualizes why one model was prioritized over the other based on validation performance.
    
    Parameters
    ----------
    all_results : dict
        Nested dictionary: model -> split -> metric -> value
    best_model_name : str
        Name of the best performing model.
    output_dir : str
        Directory to save the comparison plot.
    """
    # Prepare data for visualization
    models = list(all_results.keys())
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']
    
    # Extract validation metrics (used for model selection)
    val_data = []
    for model in models:
        val_metrics = all_results[model]['validation']
        val_data.append({
            'Model': model,
            'Accuracy': val_metrics['accuracy'],
            'Precision': val_metrics['precision'],
            'Recall': val_metrics['recall'],
            'F1-Score': val_metrics['f1_score'],
            'Log Loss': val_metrics['log_loss']
        })
    
    val_df = pd.DataFrame(val_data)
    
    # Extract test metrics for final evaluation
    test_data = []
    for model in models:
        test_metrics = all_results[model]['test']
        test_data.append({
            'Model': model,
            'Accuracy': test_metrics['accuracy'],
            'Precision': test_metrics['precision'],
            'Recall': test_metrics['recall'],
            'F1-Score': test_metrics['f1_score'],
            'Log Loss': test_metrics['log_loss']
        })
    
    test_df = pd.DataFrame(test_data)
    
    # Create a comprehensive comparison figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Model Comparison: Logistic Regression vs Random Forest\n(Why ' + best_model_name + ' was selected)', 
                 fontsize=16, fontweight='bold', y=0.995)
    
    # 1. Validation Metrics Comparison (Bar Chart)
    ax1 = axes[0, 0]
    x = np.arange(len(metrics_to_plot))
    width = 0.35
    
    # Map metric names to DataFrame column names
    metric_map = {
        'accuracy': 'Accuracy',
        'precision': 'Precision',
        'recall': 'Recall',
        'f1_score': 'F1-Score'
    }
    
    lr_vals = [val_df[val_df['Model'] == 'Logistic Regression'][metric_map[m]].values[0] 
               for m in metrics_to_plot]
    rf_vals = [val_df[val_df['Model'] == 'Random Forest'][metric_map[m]].values[0] 
               for m in metrics_to_plot]
    
    bars1 = ax1.bar(x - width/2, lr_vals, width, label='Logistic Regression', 
                    color='#3498db', alpha=0.8)
    bars2 = ax1.bar(x + width/2, rf_vals, width, label='Random Forest', 
                    color='#e74c3c', alpha=0.8)
    
    ax1.set_xlabel('Metrics', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Score', fontsize=11, fontweight='bold')
    ax1.set_title('Validation Set Performance (Used for Model Selection)', 
                  fontsize=12, fontweight='bold', pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.replace('_', ' ').title() for m in metrics_to_plot], rotation=0)
    ax1.set_ylim([0, 1.05])
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=9)
    
    # Highlight best model
    best_color = '#2ecc71' if best_model_name == 'Logistic Regression' else '#e74c3c'
    for i, metric in enumerate(metrics_to_plot):
        metric_name = metric.replace('_', ' ').title()
        lr_val = lr_vals[i]
        rf_val = rf_vals[i]
        if (best_model_name == 'Logistic Regression' and lr_val >= rf_val) or \
           (best_model_name == 'Random Forest' and rf_val >= lr_val):
            best_idx = i - width/2 if best_model_name == 'Logistic Regression' else i + width/2
            ax1.bar(best_idx, max(lr_val, rf_val), width, color=best_color, alpha=0.3, zorder=0)
    
    # 2. Validation Log Loss Comparison (Lower is Better)
    ax2 = axes[0, 1]
    lr_logloss = val_df[val_df['Model'] == 'Logistic Regression']['Log Loss'].values[0]
    rf_logloss = val_df[val_df['Model'] == 'Random Forest']['Log Loss'].values[0]
    
    colors = ['#2ecc71' if best_model_name == 'Logistic Regression' else '#3498db',
              '#2ecc71' if best_model_name == 'Random Forest' else '#e74c3c']
    bars = ax2.bar(['Logistic Regression', 'Random Forest'], 
                   [lr_logloss, rf_logloss],
                   color=colors, alpha=0.8, edgecolor='black', linewidth=2)
    
    ax2.set_ylabel('Log Loss (Lower is Better)', fontsize=11, fontweight='bold')
    ax2.set_title('Validation Log Loss (Model Selection Criterion)', 
                  fontsize=12, fontweight='bold', pad=10)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Add annotation for best model
    best_logloss = min(lr_logloss, rf_logloss)
    ax2.annotate(f'Best Model\n({best_model_name})', 
                xy=(models.index(best_model_name), best_logloss),
                xytext=(10, 20), textcoords='offset points',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
                arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0'),
                fontsize=10, fontweight='bold')
    
    # 3. Test Set Performance Comparison
    ax3 = axes[1, 0]
    lr_test_vals = [test_df[test_df['Model'] == 'Logistic Regression'][metric_map[m]].values[0] 
                    for m in metrics_to_plot]
    rf_test_vals = [test_df[test_df['Model'] == 'Random Forest'][metric_map[m]].values[0] 
                    for m in metrics_to_plot]
    
    bars3 = ax3.bar(x - width/2, lr_test_vals, width, label='Logistic Regression', 
                    color='#3498db', alpha=0.8)
    bars4 = ax3.bar(x + width/2, rf_test_vals, width, label='Random Forest', 
                    color='#e74c3c', alpha=0.8)
    
    ax3.set_xlabel('Metrics', fontsize=11, fontweight='bold')
    ax3.set_ylabel('Score', fontsize=11, fontweight='bold')
    ax3.set_title('Test Set Performance (Final Evaluation)', 
                  fontsize=12, fontweight='bold', pad=10)
    ax3.set_xticks(x)
    ax3.set_xticklabels([m.replace('_', ' ').title() for m in metrics_to_plot], rotation=0)
    ax3.set_ylim([0, 1.05])
    ax3.legend(loc='upper right', fontsize=10)
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels on bars
    for bars in [bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=9)
    
    # 4. Overall Performance Summary (Radar/Spider Chart style - using grouped bars)
    ax4 = axes[1, 1]
    
    # Prepare data for all splits
    splits = ['train', 'validation', 'test']
    split_labels = ['Train (70%)', 'Validation (10%)', 'Test (20%)']
    accuracy_data = {
        'Logistic Regression': [
            all_results['Logistic Regression'][split]['accuracy'] for split in splits
        ],
        'Random Forest': [
            all_results['Random Forest'][split]['accuracy'] for split in splits
        ]
    }
    
    x_pos = np.arange(len(split_labels))
    bars5 = ax4.bar(x_pos - width/2, accuracy_data['Logistic Regression'], width,
                    label='Logistic Regression', color='#3498db', alpha=0.8)
    bars6 = ax4.bar(x_pos + width/2, accuracy_data['Random Forest'], width,
                    label='Random Forest', color='#e74c3c', alpha=0.8)
    
    ax4.set_xlabel('Data Split', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
    ax4.set_title('Accuracy Across All Data Splits', 
                  fontsize=12, fontweight='bold', pad=10)
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(split_labels, rotation=0)
    ax4.set_ylim([0, 1.05])
    ax4.legend(loc='upper right', fontsize=10)
    ax4.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add value labels
    for bars in [bars5, bars6]:
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=9)
    
    # Highlight validation split (used for selection)
    ax4.axvline(x=1, color='green', linestyle='--', linewidth=2, alpha=0.5, 
                label='Selection Criterion')
    ax4.text(1, 1.02, 'Model Selection\nBased on This', 
             ha='center', fontsize=9, fontweight='bold', color='green')
    
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    filepath = os.path.join(output_dir, "09_model_comparison_visualization.png")
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def plot_feature_importances(
    rf_pipeline: Pipeline, feature_names: pd.Index, top_n: int = 10, output_dir: str = OUTPUT_DIR
) -> None:
    """
    Plot top N feature importances from the Random Forest model.
    Saves the plot and importance table as PNG images.

    Parameters
    ----------
    rf_pipeline : Pipeline
        Fitted Random Forest pipeline.
    feature_names : pd.Index
        Original feature names.
    top_n : int
        Number of top features to display.
    output_dir : str
        Directory to save the plots.
    """
    rf_clf: RandomForestClassifier = rf_pipeline.named_steps["classifier"]
    importances = rf_clf.feature_importances_

    importance_df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values(by="importance", ascending=False)

    print("\n=== Random Forest Feature Importances ===")
    print(importance_df)
    
    # Save feature importance table as image
    save_table_as_image(
        importance_df.round(4),
        "06_feature_importances_table",
        "Random Forest Feature Importances",
        output_dir
    )

    top_features = importance_df.head(top_n)

    plt.figure(figsize=(8, 6))
    sns.barplot(
        x="importance",
        y="feature",
        data=top_features,
        palette="viridis",
    )
    plt.title(f"Top {top_n} Feature Importances (Random Forest)")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    filepath = os.path.join(output_dir, "07_feature_importances_plot.png")
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def main() -> None:
    """
    Main function to run the entire ML pipeline.
    All plots and metrics are saved as PNG files in the output directory.
    """
    # Create output directory
    output_dir = create_output_dir()
    
    # 1. Data Loading
    csv_path = "diabetes.csv"  # Assumes file is in the same directory
    df = load_data(csv_path)

    # 2. Exploratory Data Analysis
    perform_eda(df, output_dir)

    # 3. Data Preprocessing (replace zeros with NaN for relevant columns)
    df_processed = preprocess_data(df)

    # Show missing values after zero replacement
    print("\n=== Missing Values After Zero Replacement ===")
    print(df_processed.isnull().sum())

    # 4. Data Splitting
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df_processed)

    # 5. Build Pipelines for Both Models
    feature_names = X_train.columns
    pipelines = build_pipelines(feature_names)

    # 6. Train & Evaluate Models
    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    fitted_pipelines: Dict[str, Pipeline] = {}

    for model_name, pipeline in pipelines.items():
        print(f"\n############################")
        print(f"### Model: {model_name} ###")
        print(f"############################")
        results = evaluate_model(
            pipeline,
            X_train,
            y_train,
            X_val,
            y_val,
            X_test,
            y_test,
            model_name=model_name,
            output_dir=output_dir,
        )
        all_results[model_name] = results
        fitted_pipelines[model_name] = pipeline

    # 7. Model Comparison
    comparison_df = compare_models(all_results, output_dir)

    # Determine best model based on validation log loss (lower is better)
    val_scores = (
        comparison_df.reset_index()
        .query("Split == 'validation'")
        .set_index("Model")["log_loss"]
    )
    best_model_name = val_scores.idxmin()
    print(f"\nBest model based on validation log loss: {best_model_name}")

    best_pipeline = fitted_pipelines[best_model_name]
    best_test_metrics = all_results[best_model_name]["test"]

    # 7.5. Model Comparison Visualization
    plot_model_comparison(all_results, best_model_name, output_dir)

    # 8. Feature Importance (Random Forest only)
    if "Random Forest" in fitted_pipelines:
        rf_pipeline = fitted_pipelines["Random Forest"]
        plot_feature_importances(rf_pipeline, feature_names, top_n=10, output_dir=output_dir)
    else:
        print("Random Forest pipeline not available; skipping feature importance.")

    # 9. Final Output Summary
    print("\n=== FINAL MODEL SELECTION & PERFORMANCE ===")
    print(f"Final selected model: {best_model_name}")
    print(f"Final Test Accuracy: {best_test_metrics['accuracy']:.4f}")
    print(f"Final Test Log Loss: {best_test_metrics['log_loss']:.4f}")
    print(f"Final Test Precision: {best_test_metrics['precision']:.4f}")
    print(f"Final Test Recall: {best_test_metrics['recall']:.4f}")
    print(f"Final Test F1-score: {best_test_metrics['f1_score']:.4f}")
    
    # Save final summary metrics as image
    final_summary = pd.DataFrame({
        'Metric': ['Model', 'Accuracy', 'Log Loss', 'Precision', 'Recall', 'F1-Score'],
        'Value': [
            best_model_name,
            f"{best_test_metrics['accuracy']:.4f}",
            f"{best_test_metrics['log_loss']:.4f}",
            f"{best_test_metrics['precision']:.4f}",
            f"{best_test_metrics['recall']:.4f}",
            f"{best_test_metrics['f1_score']:.4f}"
        ]
    }).set_index('Metric')
    save_table_as_image(
        final_summary,
        "08_final_model_summary",
        f"Final Model Selection & Performance: {best_model_name}",
        output_dir
    )

    # 10. Key insights (high-level, based on typical PIMA patterns)
    print("\n=== KEY INSIGHTS (High-Level) ===")
    print(
        "- Features like Glucose, BMI, Age, and Pregnancies often have strong relationships "
        "with diabetes risk in this dataset."
    )
    print(
        "- Median imputation for clinically impossible zeros (e.g., Glucose = 0) "
        "helps clean the data without discarding rows."
    )
    print(
        "- Logistic Regression provides a simple, interpretable baseline, while "
        "Random Forest can capture non-linear relationships and interactions."
    )
    print(
        "- The selected model is chosen based on validation log loss, balancing "
        "calibration (probability quality) and classification performance."
    )
    
    print(f"\n=== ALL PLOTS AND METRICS SAVED ===")
    print(f"All visualizations and metrics have been saved as PNG files in: {output_dir}/")
    print(f"Total files saved: Check the '{output_dir}' directory for all outputs.")


if __name__ == "__main__":
    main()


