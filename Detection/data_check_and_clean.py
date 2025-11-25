#!/usr/bin/env python3
"""
Data Check and Clean Script

A comprehensive data cleaning script for fraud detection datasets.
Handles missing values, duplicates, and provides detailed diagnostics.

Author: AI Assistant
Date: September 2025
"""

import pandas as pd
import numpy as np
import argparse
import json
from pathlib import Path
import sys


def detect_target_column(df, target_name=None):
    """
    Auto-detect the target column if not provided.
    
    Args:
        df (pd.DataFrame): Input dataframe
        target_name (str, optional): Explicit target column name
    
    Returns:
        str: Name of the target column
    """
    if target_name:
        if target_name not in df.columns:
            raise ValueError(f"Specified target column '{target_name}' not found in dataset")
        return target_name
    
    # Common target column names for fraud detection
    possible_targets = ['label', 'fraud', 'class', 'isfraud', 'is_fraud', 'target', 'y', 'Class']
    
    for target in possible_targets:
        if target in df.columns:
            print(f"Auto-detected target column: '{target}'")
            return target
    
    raise ValueError(f"Could not auto-detect target column. Dataset columns: {list(df.columns)}")


def print_dataset_diagnostics(df, target_col):
    """
    Print comprehensive dataset diagnostics.
    
    Args:
        df (pd.DataFrame): Input dataframe
        target_col (str): Name of target column
    """
    print("=" * 60)
    print("INITIAL DATASET DIAGNOSTICS")
    print("=" * 60)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    print("\nData types:")
    for col, dtype in df.dtypes.items():
        print(f"  {col}: {dtype}")
    
    print(f"\nFirst 5 rows:")
    print(df.head())
    
    print(f"\nTarget variable '{target_col}' distribution:")
    target_counts = df[target_col].value_counts().sort_index()
    for value, count in target_counts.items():
        pct = (count / len(df)) * 100
        print(f"  {value}: {count} ({pct:.2f}%)")
    
    print("\nMissing values analysis:")
    missing_info = df.isnull().sum()
    missing_pct = (missing_info / len(df)) * 100
    missing_df = pd.DataFrame({
        'Missing_Count': missing_info,
        'Missing_Percentage': missing_pct
    }).sort_values('Missing_Percentage', ascending=False)
    
    for col, row in missing_df.iterrows():
        if row['Missing_Count'] > 0:
            print(f"  {col}: {int(row['Missing_Count'])} ({row['Missing_Percentage']:.2f}%)")
    
    if missing_info.sum() == 0:
        print("  No missing values found!")
    
    total_missing_rows = df.isnull().any(axis=1).sum()
    print(f"\nRows with any missing values: {total_missing_rows} ({(total_missing_rows/len(df)*100):.2f}%)")
    
    # Missing values by class
    if missing_info.sum() > 0:
        print(f"\nMissing values by target class:")
        for target_val in sorted(df[target_col].unique()):
            subset = df[df[target_col] == target_val]
            missing_rows = subset.isnull().any(axis=1).sum()
            print(f"  {target_col}={target_val}: {missing_rows} rows with missing values")


def clean_dataset(df, target_col, drop_col_thresh=0.6):
    """
    Clean the dataset according to specified rules.
    
    Args:
        df (pd.DataFrame): Input dataframe
        target_col (str): Name of target column
        drop_col_thresh (float): Threshold for dropping columns with missing values
    
    Returns:
        tuple: (cleaned_df, cleaning_report)
    """
    print("\n" + "=" * 60)
    print("STARTING DATA CLEANING PROCESS")
    print("=" * 60)
    
    cleaning_report = {
        'initial_shape': df.shape,
        'columns_dropped': [],
        'rows_dropped_non_fraud': 0,
        'rows_imputed_fraud': 0,
        'duplicates_removed': 0,
        'imputation_details': {}
    }
    
    df_clean = df.copy()
    
    # Step 1: Drop columns with missing percentage > threshold
    print(f"\nStep 1: Dropping columns with missing percentage > {drop_col_thresh}")
    missing_pct = (df_clean.isnull().sum() / len(df_clean))
    cols_to_drop = missing_pct[missing_pct > drop_col_thresh].index.tolist()
    
    if cols_to_drop:
        print(f"Dropping columns: {cols_to_drop}")
        df_clean = df_clean.drop(columns=cols_to_drop)
        cleaning_report['columns_dropped'] = cols_to_drop
    else:
        print("No columns to drop based on missing value threshold")
    
    # Define feature columns (all except target)
    feature_cols = [col for col in df_clean.columns if col != target_col]
    print(f"\nFeature columns: {feature_cols}")
    
    # Step 2: Handle non-fraud cases (target == 0) - drop rows with ANY missing values
    print(f"\nStep 2: Removing non-fraud rows with any missing values")
    non_fraud_mask = df_clean[target_col] == 0
    non_fraud_with_missing = non_fraud_mask & df_clean[feature_cols].isnull().any(axis=1)
    rows_to_drop = non_fraud_with_missing.sum()
    
    if rows_to_drop > 0:
        print(f"Dropping {rows_to_drop} non-fraud rows with missing values")
        df_clean = df_clean[~non_fraud_with_missing]
        cleaning_report['rows_dropped_non_fraud'] = rows_to_drop
    else:
        print("No non-fraud rows with missing values to drop")
    
    # Step 3: Handle fraud cases (target == 1) - impute missing values
    print(f"\nStep 3: Imputing missing values for fraud cases")
    fraud_mask = df_clean[target_col] == 1
    fraud_data = df_clean[fraud_mask]
    
    if fraud_data.empty:
        print("No fraud cases found for imputation")
    else:
        rows_with_missing_fraud = fraud_data[feature_cols].isnull().any(axis=1).sum()
        if rows_with_missing_fraud > 0:
            print(f"Found {rows_with_missing_fraud} fraud cases with missing values")
            cleaning_report['rows_imputed_fraud'] = rows_with_missing_fraud
            
            for col in feature_cols:
                if fraud_data[col].isnull().sum() > 0:
                    print(f"  Imputing column '{col}'...")
                    
                    if pd.api.types.is_numeric_dtype(df_clean[col]):
                        # Numeric: use mean of fraud cases
                        impute_value = fraud_data[col].mean()
                        # If fraud mean is NaN (all fraud cases missing), use overall mean
                        if pd.isna(impute_value):
                            impute_value = df_clean[col].mean()
                            print(f"    All fraud cases missing, using overall mean: {impute_value:.4f}")
                            cleaning_report['imputation_details'][col] = f"overall_mean: {impute_value:.4f}"
                        else:
                            print(f"    Using fraud cases mean: {impute_value:.4f}")
                            cleaning_report['imputation_details'][col] = f"fraud_mean: {impute_value:.4f}"
                    else:
                        # Categorical: use mode of fraud cases
                        mode_values = fraud_data[col].mode()
                        if len(mode_values) > 0:
                            impute_value = mode_values.iloc[0]
                            print(f"    Using fraud cases mode: '{impute_value}'")
                            cleaning_report['imputation_details'][col] = f"fraud_mode: {impute_value}"
                        else:
                            # If no fraud mode, use overall mode as fallback
                            overall_mode = df_clean[col].mode()
                            if len(overall_mode) > 0:
                                impute_value = overall_mode.iloc[0]
                                print(f"    No fraud mode, using overall mode: '{impute_value}'")
                                cleaning_report['imputation_details'][col] = f"overall_mode: {impute_value}"
                            else:
                                impute_value = 'Missing'
                                print(f"    No mode found, using 'Missing'")
                                cleaning_report['imputation_details'][col] = "default: Missing"
                    
                    # Apply imputation only to fraud cases with missing values
                    mask = fraud_mask & df_clean[col].isnull()
                    df_clean.loc[mask, col] = impute_value
                    
                    missing_after = df_clean.loc[fraud_mask, col].isnull().sum()
                    print(f"    Missing values after imputation: {missing_after}")
        else:
            print("No missing values in fraud cases to impute")
    
    # Step 4: Remove duplicates (only for target == 0)
    print(f"\nStep 4: Removing duplicate rows for non-fraud cases")
    initial_len = len(df_clean)
    
    # Find duplicates based on feature columns only
    duplicated_mask = df_clean.duplicated(subset=feature_cols, keep='first')
    non_fraud_duplicates = duplicated_mask & (df_clean[target_col] == 0)
    
    duplicates_to_remove = non_fraud_duplicates.sum()
    if duplicates_to_remove > 0:
        print(f"Removing {duplicates_to_remove} duplicate non-fraud rows")
        df_clean = df_clean[~non_fraud_duplicates]
        cleaning_report['duplicates_removed'] = duplicates_to_remove
    else:
        print("No duplicate non-fraud rows to remove")
    
    cleaning_report['final_shape'] = df_clean.shape
    
    print(f"\nCleaning completed!")
    print(f"Shape change: {cleaning_report['initial_shape']} -> {cleaning_report['final_shape']}")
    
    return df_clean, cleaning_report


def print_final_diagnostics(df, target_col):
    """
    Print final dataset diagnostics after cleaning.
    
    Args:
        df (pd.DataFrame): Cleaned dataframe
        target_col (str): Name of target column
    """
    print("\n" + "=" * 60)
    print("FINAL DATASET DIAGNOSTICS")
    print("=" * 60)
    
    print(f"Final shape: {df.shape}")
    
    print(f"\nFinal target distribution:")
    target_counts = df[target_col].value_counts().sort_index()
    for value, count in target_counts.items():
        pct = (count / len(df)) * 100
        print(f"  {value}: {count} ({pct:.2f}%)")
    
    # Check for remaining missing values
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        print(f"\nWARNING: {missing_count} missing values still remain!")
        print(df.isnull().sum()[df.isnull().sum() > 0])
    else:
        print(f"\nNo missing values remaining ✓")


def save_report(cleaning_report, output_path):
    """
    Save cleaning report as JSON file.
    
    Args:
        cleaning_report (dict): Report dictionary
        output_path (str): Path to output CSV file
    """
    report_path = Path(output_path).with_suffix('.json')
    
    # Make report JSON serializable
    serializable_report = {}
    for key, value in cleaning_report.items():
        if isinstance(value, tuple):
            serializable_report[key] = list(value)
        elif isinstance(value, np.int64):
            serializable_report[key] = int(value)
        elif isinstance(value, np.float64):
            serializable_report[key] = float(value)
        else:
            serializable_report[key] = value
    
    with open(report_path, 'w') as f:
        json.dump(serializable_report, f, indent=2)
    
    print(f"\nCleaning report saved to: {report_path}")


def main():
    """Main function to handle command-line arguments and execute cleaning."""
    parser = argparse.ArgumentParser(
        description="Data Check and Clean Script for Fraud Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with auto-detection
  python data_check_and_clean.py --input payment_fraud.csv
  
  # Specify target column and output file
  python data_check_and_clean.py --input data.csv --target fraud --output clean_data.csv
  
  # Custom column drop threshold
  python data_check_and_clean.py --input data.csv --drop-col-thresh 0.8
  
  # Full specification
  python data_check_and_clean.py --input fraud_data.csv --output cleaned_fraud.csv --target label --drop-col-thresh 0.5
        """
    )
    
    parser.add_argument('--input', required=True, help='Path to input CSV file')
    parser.add_argument('--output', default='cleaned_data.csv', help='Path to output cleaned CSV (default: cleaned_data.csv)')
    parser.add_argument('--target', help='Target column name (auto-detect if omitted)')
    parser.add_argument('--drop-col-thresh', type=float, default=0.6, 
                        help='Drop columns with missing percentage > this threshold (default: 0.6)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not (0 <= args.drop_col_thresh <= 1):
        parser.error("--drop-col-thresh must be between 0 and 1")
    
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file '{args.input}' not found")
        sys.exit(1)
    
    try:
        # Load dataset
        print(f"Loading dataset from: {args.input}")
        df = pd.read_csv(args.input)
        print(f"Dataset loaded successfully!")
        
        # Detect target column
        target_col = detect_target_column(df, args.target)
        
        # Print initial diagnostics
        print_dataset_diagnostics(df, target_col)
        
        # Clean dataset
        df_clean, report = clean_dataset(df, target_col, args.drop_col_thresh)
        
        # Print final diagnostics
        print_final_diagnostics(df_clean, target_col)
        
        # Save cleaned dataset
        print(f"\nSaving cleaned dataset to: {args.output}")
        df_clean.to_csv(args.output, index=False)
        print(f"Cleaned dataset saved successfully!")
        
        # Save report
        save_report(report, args.output)
        
        print("\n" + "=" * 60)
        print("CLEANING SUMMARY")
        print("=" * 60)
        print(f"Initial shape: {report['initial_shape']}")
        print(f"Final shape: {report['final_shape']}")
        print(f"Columns dropped: {len(report['columns_dropped'])}")
        print(f"Non-fraud rows dropped: {report['rows_dropped_non_fraud']}")
        print(f"Fraud rows imputed: {report['rows_imputed_fraud']}")
        print(f"Duplicates removed: {report['duplicates_removed']}")
        print(f"Total rows removed: {report['initial_shape'][0] - report['final_shape'][0]}")
        
        if report['imputation_details']:
            print(f"\nImputation details:")
            for col, detail in report['imputation_details'].items():
                print(f"  {col}: {detail}")
        
        print("\nData cleaning completed successfully! ✓")
        
    except Exception as e:
        print(f"Error during processing: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()