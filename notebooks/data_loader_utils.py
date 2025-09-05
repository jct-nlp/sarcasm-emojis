"""
Robust data loading utilities for handling various text encodings
"""

import pandas as pd
import chardet
import numpy as np
from typing import Optional, List, Tuple
import warnings

def detect_encoding(file_path: str, sample_size: int = 10000) -> str:
    """
    Detect the encoding of a file by reading a sample
    
    Args:
        file_path: Path to the file
        sample_size: Number of bytes to sample for detection
    
    Returns:
        Detected encoding string
    """
    try:
        with open(file_path, 'rb') as f:
            raw_data = f.read(sample_size)
            result = chardet.detect(raw_data)
            encoding = result.get('encoding', 'utf-8')
            confidence = result.get('confidence', 0)
            
            print(f"Detected encoding: {encoding} (confidence: {confidence:.2f})")
            return encoding
    except Exception as e:
        print(f"Error detecting encoding: {e}")
        return 'utf-8'

def clean_text(text: str) -> str:
    """
    Clean text by removing problematic characters and normalizing
    
    Args:
        text: Input text string
    
    Returns:
        Cleaned text string
    """
    if not isinstance(text, str):
        return str(text)
    
    # Remove or replace problematic characters
    text = text.replace('\x12', '')  # Remove problematic byte
    text = text.replace('\x19', "'")  # Replace with apostrophe
    text = text.replace('\xac', ' ')  # Replace with space
    text = text.replace('\r\n', ' ')  # Replace CRLF with space
    text = text.replace('\n', ' ')    # Replace LF with space
    text = text.replace('\r', ' ')    # Replace CR with space
    
    # Normalize multiple spaces
    import re
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def load_csv_robust(file_path: str, encodings: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Robustly load CSV file trying multiple encodings
    
    Args:
        file_path: Path to CSV file
        encodings: List of encodings to try. If None, will auto-detect
    
    Returns:
        DataFrame with loaded data
    """
    if encodings is None:
        detected_encoding = detect_encoding(file_path)
        encodings = [detected_encoding, 'utf-8', 'latin-1', 'iso-8859-1', 'cp1252', 'utf-16']
    
    for encoding in encodings:
        try:
            print(f"Trying encoding: {encoding}")
            df = pd.read_csv(file_path, encoding=encoding, on_bad_lines='skip')
            
            # Clean text columns
            for col in df.columns:
                if df[col].dtype == 'object':  # Text columns
                    df[col] = df[col].astype(str).apply(clean_text)
            
            print(f"Successfully loaded with encoding: {encoding}")
            print(f"Shape: {df.shape}")
            print(f"Columns: {list(df.columns)}")
            
            return df
            
        except UnicodeDecodeError as e:
            print(f"Failed with {encoding}: {e}")
            continue
        except Exception as e:
            print(f"Error with {encoding}: {e}")
            continue
    
    raise ValueError(f"Could not load file {file_path} with any of the tried encodings: {encodings}")

def load_sarcasm_datasets(base_path: str = "../datasets/") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load sarcasm datasets with robust encoding handling
    
    Args:
        base_path: Base path to datasets directory
    
    Returns:
        Tuple of (sarcastic_df, non_sarcastic_df)
    """
    try:
        print("Loading sarcastic tweets dataset...")
        sarcastic_df = load_csv_robust(f"{base_path}sarc_emojis_1000.csv")
        
        print("\nLoading non-sarcastic tweets dataset...")
        non_sarcastic_df = load_csv_robust(f"{base_path}not_sarc_emojis_1000.csv")
        
        # Validate data structure
        required_columns = ['label', 'text']
        for col in required_columns:
            if col not in sarcastic_df.columns:
                raise ValueError(f"Missing column '{col}' in sarcastic dataset")
            if col not in non_sarcastic_df.columns:
                raise ValueError(f"Missing column '{col}' in non-sarcastic dataset")
        
        print(f"\nSarcastic dataset: {sarcastic_df.shape[0]} samples")
        print(f"Non-sarcastic dataset: {non_sarcastic_df.shape[0]} samples")
        
        return sarcastic_df, non_sarcastic_df
        
    except Exception as e:
        print(f"Error loading datasets: {e}")
        raise

def prepare_sarcasm_data(sarcastic_df: pd.DataFrame, 
                        non_sarcastic_df: pd.DataFrame,
                        sample_fraction: float = 1.0,
                        random_state: int = 42) -> pd.DataFrame:
    """
    Prepare combined sarcasm detection dataset
    
    Args:
        sarcastic_df: Sarcastic tweets dataframe
        non_sarcastic_df: Non-sarcastic tweets dataframe
        sample_fraction: Fraction of data to sample (for testing)
        random_state: Random seed for reproducibility
    
    Returns:
        Combined dataframe with text and class labels
    """
    # Create copies to avoid modifying original data
    sarc_df = sarcastic_df.copy()
    non_sarc_df = non_sarcastic_df.copy()
    
    # Combine text with emoji (label)
    sarc_df['text'] = sarc_df['text'].astype(str) + ' ' + sarc_df['label'].astype(str)
    non_sarc_df['text'] = non_sarc_df['text'].astype(str) + ' ' + non_sarc_df['label'].astype(str)
    
    # Add class labels
    sarc_df['class'] = 1  # Sarcastic
    non_sarc_df['class'] = 0  # Non-sarcastic
    
    # Combine datasets
    combined_df = pd.concat([sarc_df, non_sarc_df], ignore_index=True)
    
    # Sample if requested
    if sample_fraction < 1.0:
        combined_df = combined_df.sample(frac=sample_fraction, random_state=random_state).reset_index(drop=True)
    
    # Final cleaning
    combined_df['text'] = combined_df['text'].apply(clean_text)
    
    # Remove any rows with empty text
    combined_df = combined_df[combined_df['text'].str.strip() != '']
    
    print(f"Final combined dataset shape: {combined_df.shape}")
    print(f"Class distribution:\n{combined_df['class'].value_counts()}")
    
    return combined_df

def validate_emoji_data(df: pd.DataFrame) -> dict:
    """
    Validate and analyze emoji distribution in the dataset
    
    Args:
        df: DataFrame with text and label columns
    
    Returns:
        Dictionary with validation results and statistics
    """
    results = {
        'total_samples': len(df),
        'unique_emojis': [],
        'emoji_counts': {},
        'text_stats': {},
        'validation_errors': []
    }
    
    try:
        # Extract emojis (assuming they're the last token)
        df['emoji'] = df['text'].str.split().str[-1]
        results['unique_emojis'] = df['emoji'].unique().tolist()
        results['emoji_counts'] = df['emoji'].value_counts().to_dict()
        
        # Text statistics
        df['text_length'] = df['text'].str.len()
        df['word_count'] = df['text'].str.split().str.len()
        
        results['text_stats'] = {
            'avg_text_length': df['text_length'].mean(),
            'avg_word_count': df['word_count'].mean(),
            'min_text_length': df['text_length'].min(),
            'max_text_length': df['text_length'].max()
        }
        
        # Validation checks
        if len(results['unique_emojis']) < 10:
            results['validation_errors'].append(f"Only {len(results['unique_emojis'])} unique emojis found")
        
        if results['text_stats']['min_text_length'] < 5:
            results['validation_errors'].append("Some texts are very short")
        
        print(f"Found {len(results['unique_emojis'])} unique emojis")
        print(f"Average text length: {results['text_stats']['avg_text_length']:.1f} characters")
        print(f"Average word count: {results['text_stats']['avg_word_count']:.1f} words")
        
        if results['validation_errors']:
            print("Validation warnings:")
            for error in results['validation_errors']:
                print(f"  - {error}")
        
    except Exception as e:
        results['validation_errors'].append(f"Error during validation: {e}")
    
    return results

if __name__ == "__main__":
    # Test the data loading utilities
    try:
        print("Testing robust data loading...")
        sarcastic_df, non_sarcastic_df = load_sarcasm_datasets()
        combined_df = prepare_sarcasm_data(sarcastic_df, non_sarcastic_df, sample_fraction=0.1)
        validation_results = validate_emoji_data(combined_df)
        print("Data loading test completed successfully!")
        
    except Exception as e:
        print(f"Test failed: {e}")