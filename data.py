"""
Data loading and preprocessing pipeline for NYC Taxi Autoencoder.

This module handles:
- Loading data from CSV or Parquet files
- Selecting numeric features
- Handling missing values
- Standardizing features
- Converting to numpy arrays or PyTorch tensors
"""

import os
from pathlib import Path
from typing import Optional, Tuple, List, Union

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


class TaxiDataLoader:
    """
    Simple data loader for NYC taxi preprocessed data.
    
    This class loads data, handles basic cleaning, and applies standardization
    using sklearn's StandardScaler.
    """
    
    def __init__(self, file_path: Union[str, Path]):
        """
        Initialize the data loader.
        
        Parameters
        ----------
        file_path : str or Path
            Path to the data file (CSV or Parquet).
        """
        self.file_path = Path(file_path)
        self.df = None
        self.scaler = None
        self.fitted_features = None
    
    def load(self, nrows: Optional[int] = None) -> pd.DataFrame:
        """
        Load data from CSV or Parquet file.
        
        Automatically detects file format based on extension.
        
        Parameters
        ----------
        nrows : int, optional
            Maximum number of rows to read. If None, reads all rows.
        
        Returns
        -------
        pd.DataFrame
            Loaded dataframe.
        
        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        ValueError
            If the file format is not CSV or Parquet.
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.file_path}")
        
        file_ext = self.file_path.suffix.lower()
        
        print(f"Loading data from {self.file_path}...")
        
        if file_ext == ".csv":
            # Load from CSV with better numeric parsing
            self.df = pd.read_csv(self.file_path, nrows=nrows, low_memory=False)
            # Force numeric conversion for common taxi columns
            numeric_cols = [
                'trip_distance', 'fare_amount', 'extra', 'mta_tax', 'tip_amount', 
                'tolls_amount', 'improvement_surcharge', 'total_amount', 
                'congestion_surcharge', 'passenger_count'
            ]
            for col in numeric_cols:
                if col in self.df.columns:
                    self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
        elif file_ext == ".parquet":
            # Load from Parquet
            self.df = pd.read_parquet(self.file_path)
            if nrows is not None:
                self.df = self.df.head(nrows)
        else:
            raise ValueError(
                f"Unsupported file format: {file_ext}. "
                f"Supported formats: .csv, .parquet"
            )
        
        print(f"Loaded {len(self.df)} rows, {len(self.df.columns)} columns")
        print(f"Data types:\n{self.df.dtypes}")
        return self.df
    
    def select_features(self, feature_columns: List[str]) -> pd.DataFrame:
        """
        Select specific numeric columns from the data.
        
        Parameters
        ----------
        feature_columns : list of str
            Names of columns to keep.
        
        Returns
        -------
        pd.DataFrame
            Dataframe with only selected columns.
        
        Raises
        ------
        ValueError
            If any selected column does not exist or is not numeric.
        """
        if self.df is None:
            raise ValueError("Data not loaded. Call load() first.")
        
        # Check that all requested columns exist
        missing_cols = [col for col in feature_columns if col not in self.df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns: {missing_cols}")
        
        # Select columns
        df_selected = self.df[feature_columns].copy()
        
        # Check that all columns are numeric
        non_numeric = df_selected.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric:
            print(f"Debug: Non-numeric columns found: {non_numeric}")
            print(f"Debug: Data types for selected columns:\n{df_selected.dtypes}")
            print(f"Debug: Sample values for non-numeric columns:")
            for col in non_numeric:
                print(f"  {col}: {df_selected[col].head(3).tolist()}")
            raise ValueError(
                f"Non-numeric columns found: {non_numeric}. "
                f"Only numeric columns are supported."
            )
        
        print(f"Selected {len(feature_columns)} numeric features")
        return df_selected
    
    def drop_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove rows with any missing values.
        
        Parameters
        ----------
        df : pd.DataFrame
            Input dataframe.
        
        Returns
        -------
        pd.DataFrame
            Dataframe with rows containing NaN removed.
        """
        initial_rows = len(df)
        df_clean = df.dropna()
        dropped = initial_rows - len(df_clean)
        
        if dropped > 0:
            print(f"Dropped {dropped} rows with missing values")
        
        return df_clean
    
    def fit_scaler(self, df: pd.DataFrame) -> "TaxiDataLoader":
        """
        Fit StandardScaler on the data.
        
        This should be called on training data only.
        
        Parameters
        ----------
        df : pd.DataFrame
            Data to fit the scaler on.
        
        Returns
        -------
        self
            Returns self for method chaining.
        """
        if df.shape[0] == 0:
            raise ValueError("Cannot fit scaler on empty dataframe")
        
        self.scaler = StandardScaler()
        self.scaler.fit(df.values)
        self.fitted_features = df.columns.tolist()
        
        print(f"Scaler fitted on {len(df)} rows")
        return self
    
    def standardize(self, df: pd.DataFrame) -> np.ndarray:
        """
        Standardize features using the fitted scaler.
        
        Features are normalized to mean=0, std=1.
        
        Parameters
        ----------
        df : pd.DataFrame
            Data to standardize.
        
        Returns
        -------
        np.ndarray
            Standardized data with shape (n_samples, n_features).
        
        Raises
        ------
        ValueError
            If scaler is not fitted yet.
        """
        if self.scaler is None:
            raise ValueError(
                "Scaler not fitted. Call fit_scaler() on training data first."
            )
        
        # Ensure dataframe has the same columns and order as training data
        if set(df.columns) != set(self.fitted_features):
            raise ValueError(
                f"Column mismatch. Expected: {self.fitted_features}, "
                f"Got: {df.columns.tolist()}"
            )
        
        # Reorder columns to match fitted scaler
        df_aligned = df[self.fitted_features]
        
        # Apply standardization
        standardized = self.scaler.transform(df_aligned.values)
        
        return standardized
    
    def preprocess(
        self,
        feature_columns: List[str],
        fit_scaler: bool = False,
    ) -> np.ndarray:
        """
        Full preprocessing pipeline: select features, drop missing, standardize.
        
        Parameters
        ----------
        feature_columns : list of str
            Names of columns to use as features.
        fit_scaler : bool, optional
            If True, fit the scaler on this data. Should be True for training
            data and False for test/validation data. Default: False.
        
        Returns
        -------
        np.ndarray
            Preprocessed feature matrix of shape (n_samples, n_features).
        """
        # Step 1: Select features
        df_selected = self.select_features(feature_columns)
        
        # Step 2: Drop rows with missing values
        df_clean = self.drop_missing(df_selected)
        
        # Step 3: Standardize
        if fit_scaler:
            self.fit_scaler(df_clean)
        
        features = self.standardize(df_clean)
        
        print(f"Preprocessing complete: {features.shape}")
        return features
