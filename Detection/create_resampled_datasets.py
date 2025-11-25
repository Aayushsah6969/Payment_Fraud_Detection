#!/usr/bin/env python3
"""
Resampling Script for Fraud Detection Dataset
Creates multiple resampled datasets using different techniques.

Author: Data Science Pipeline
Date: September 2025
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import ADASYN
import os

def print_class_distribution(y, dataset_name):
    """Print class distribution with percentages"""
    counts = y.value_counts().sort_index()
    total = len(y)
    print(f"\n{dataset_name} class distribution:")
    for label, count in counts.items():
        percentage = (count / total) * 100
        class_name = "Non-fraud" if label == 0 else "Fraud"
        print(f"  {class_name} ({label}): {count:,} ({percentage:.2f}%)")
    
    if len(counts) == 2:
        ratio = counts[0] / counts[1]
        print(f"  Ratio (Non-fraud:Fraud): {ratio:.2f}:1")
    
    return counts

def main():
    print("=" * 60)
    print("FRAUD DETECTION DATASET RESAMPLING")
    print("=" * 60)
    
    # Load cleaned dataset
    print("Loading cleaned dataset...")
    df = pd.read_csv("cleaned_payment_fraud.csv")
    print(f"Loaded dataset shape: {df.shape}")
    
    # Separate features and target
    X = df.drop("label", axis=1)
    y = df["label"]
    
    print_class_distribution(y, "Original dataset")
    
    # ================================================================
    # ENCODE CATEGORICAL FEATURES
    # ================================================================
    print(f"\n{'='*60}")
    print("CATEGORICAL FEATURE ENCODING")
    print("=" * 60)
    
    # Identify categorical columns
    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    print(f"Categorical columns found: {categorical_cols}")
    
    # Store encoders for later use
    encoders = {}
    X_encoded = X.copy()
    
    if categorical_cols:
        for col in categorical_cols:
            print(f"Encoding column '{col}'...")
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
            
            # Show encoding mapping
            unique_vals = X[col].unique()[:5]  # Show first 5 unique values
            encoded_vals = le.transform(unique_vals.astype(str))
            print(f"  Sample mapping: {dict(zip(unique_vals, encoded_vals))}")
            if len(X[col].unique()) > 5:
                print(f"  ... and {len(X[col].unique()) - 5} more values")
    else:
        print("No categorical columns found.")
    
    print(f"Final feature shape after encoding: {X_encoded.shape}")
    print(f"Data types after encoding:")
    for col in X_encoded.columns:
        print(f"  {col}: {X_encoded[col].dtype}")
    
    # Use encoded features for resampling
    X = X_encoded
    
    # Create Data directory if it doesn't exist
    os.makedirs("Data", exist_ok=True)
    
    print(f"\n{'='*60}")
    print("TRAIN-TEST SPLIT")
    print("=" * 60)
    
    # Split train/test (stratified to maintain class distribution)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    
    print_class_distribution(y_train, "Training set (before resampling)")
    test_counts = print_class_distribution(y_test, "Test set")
    
    print(f"\n{'='*60}")
    print("RESAMPLING TECHNIQUES")
    print("=" * 60)
    
    # ================================================================
    # 1. BASELINE (No Resampling)
    # ================================================================
    print(f"\n{'-'*40}")
    print("1. BASELINE (No Resampling)")
    print("-" * 40)
    
    # For baseline, save both encoded and decoded versions
    train_baseline_encoded = pd.concat([X_train, y_train], axis=1)
    test_baseline_encoded = pd.concat([X_test, y_test], axis=1)
    
    # Also create decoded versions for interpretability
    train_baseline_decoded = train_baseline_encoded.copy()
    test_baseline_decoded = test_baseline_encoded.copy()
    
    # Decode categorical columns back to original values
    for col, encoder in encoders.items():
        train_baseline_decoded[col] = encoder.inverse_transform(train_baseline_encoded[col])
        test_baseline_decoded[col] = encoder.inverse_transform(test_baseline_encoded[col])
    
    # Save encoded versions (for ML algorithms)
    train_baseline_encoded.to_csv("Data/train_baseline.csv", index=False)
    test_baseline_encoded.to_csv("Data/test_baseline.csv", index=False)
    
    print("✓ Saved: Data/train_baseline.csv (encoded)")
    print("✓ Saved: Data/test_baseline.csv (encoded)")
    print_class_distribution(y_train, "Baseline training set")
    
    # ================================================================
    # 2. SMOTE + TomekLinks
    # ================================================================
    print(f"\n{'-'*40}")
    print("2. SMOTE + TomekLinks")
    print("-" * 40)
    
    try:
        # Use sampling_strategy='auto' for 1:1 ratio
        smote_tomek = SMOTETomek(random_state=42, sampling_strategy='auto')
        X_smote, y_smote = smote_tomek.fit_resample(X_train, y_train)
        
        train_smote = pd.concat([
            pd.DataFrame(X_smote, columns=X_train.columns), 
            pd.Series(y_smote, name='label')
        ], axis=1)
        
        train_smote.to_csv("Data/train_smote_tomek.csv", index=False)
        test_baseline_encoded.to_csv("Data/test_smote_tomek.csv", index=False)  # same test set
        
        print("✓ Saved: Data/train_smote_tomek.csv")
        print("✓ Saved: Data/test_smote_tomek.csv")
        print_class_distribution(pd.Series(y_smote), "SMOTE+TomekLinks training set")
        
    except Exception as e:
        print(f"❌ Error with SMOTE+TomekLinks: {e}")
        print("Trying with different parameters...")
        
        # Fallback: try with specific sampling strategy
        try:
            smote_tomek = SMOTETomek(random_state=42, sampling_strategy={1: y_train.value_counts()[0]})
            X_smote, y_smote = smote_tomek.fit_resample(X_train, y_train)
            
            train_smote = pd.concat([
                pd.DataFrame(X_smote, columns=X_train.columns), 
                pd.Series(y_smote, name='label')
            ], axis=1)
            
            train_smote.to_csv("Data/train_smote_tomek.csv", index=False)
            test_baseline_encoded.to_csv("Data/test_smote_tomek.csv", index=False)
            
            print("✓ Saved: Data/train_smote_tomek.csv (with fallback parameters)")
            print("✓ Saved: Data/test_smote_tomek.csv")
            print_class_distribution(pd.Series(y_smote), "SMOTE+TomekLinks training set")
            
        except Exception as e2:
            print(f"❌ SMOTE+TomekLinks failed completely: {e2}")
    
    # ================================================================
    # 3. ADASYN
    # ================================================================
    print(f"\n{'-'*40}")
    print("3. ADASYN")
    print("-" * 40)
    
    try:
        # Use sampling_strategy='auto' for 1:1 ratio
        adasyn = ADASYN(random_state=42, sampling_strategy='auto')
        X_adasyn, y_adasyn = adasyn.fit_resample(X_train, y_train)
        
        train_adasyn = pd.concat([
            pd.DataFrame(X_adasyn, columns=X_train.columns), 
            pd.Series(y_adasyn, name='label')
        ], axis=1)
        
        train_adasyn.to_csv("Data/train_adasyn.csv", index=False)
        test_baseline_encoded.to_csv("Data/test_adasyn.csv", index=False)  # same test set
        
        print("✓ Saved: Data/train_adasyn.csv")
        print("✓ Saved: Data/test_adasyn.csv")
        print_class_distribution(pd.Series(y_adasyn), "ADASYN training set")
        
    except Exception as e:
        print(f"❌ Error with ADASYN: {e}")
        print("Trying with different parameters...")
        
        # Fallback: try with specific sampling strategy
        try:
            adasyn = ADASYN(random_state=42, sampling_strategy={1: y_train.value_counts()[0]})
            X_adasyn, y_adasyn = adasyn.fit_resample(X_train, y_train)
            
            train_adasyn = pd.concat([
                pd.DataFrame(X_adasyn, columns=X_train.columns), 
                pd.Series(y_adasyn, name='label')
            ], axis=1)
            
            train_adasyn.to_csv("Data/train_adasyn.csv", index=False)
            test_baseline_encoded.to_csv("Data/test_adasyn.csv", index=False)
            
            print("✓ Saved: Data/train_adasyn.csv (with fallback parameters)")
            print("✓ Saved: Data/test_adasyn.csv")
            print_class_distribution(pd.Series(y_adasyn), "ADASYN training set")
            
        except Exception as e2:
            print(f"❌ ADASYN failed completely: {e2}")
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print("=" * 60)
    print("All resampled datasets have been created and saved in the Data/ folder!")
    print("\nGenerated files:")
    
    files_to_check = [
        "Data/train_baseline.csv", "Data/test_baseline.csv",
        "Data/train_smote_tomek.csv", "Data/test_smote_tomek.csv", 
        "Data/train_adasyn.csv", "Data/test_adasyn.csv"
    ]
    
    for file_path in files_to_check:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path) / 1024  # KB
            print(f"  ✓ {file_path} ({size:.1f} KB)")
        else:
            print(f"  ❌ {file_path} (missing)")
    
    print(f"\nTest set is consistent across all techniques:")
    print(f"  Shape: {X_test.shape}")
    print(f"  Non-fraud: {test_counts[0]:,}, Fraud: {test_counts[1]:,}")
    
    print(f"\n🎉 Resampling pipeline completed successfully!")

if __name__ == "__main__":
    main()