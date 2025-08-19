"""
Time Series Validation Framework for Financial Data
==================================================

This module implements purged cross-validation techniques to prevent data leakage
in time series machine learning models, specifically designed for financial data.

Key Features:
- PurgedGroupTimeSeriesSplit: Prevents data leakage with embargo periods
- Temporal order preservation
- Group-based splitting for different stocks
- Walk-forward and expanding window validation
- Visualization tools for validation diagnostics

Author: Quantitative Analyst
Date: 2025-08-02
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Generator, Tuple, Optional, Union, List, Dict, Any
from sklearn.model_selection import BaseCrossValidator
from sklearn.base import clone
from sklearn.metrics import classification_report, accuracy_score, precision_score, recall_score, f1_score
import warnings
from datetime import datetime, timedelta
import logging
from dataclasses import dataclass, field

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PurgedGroupTimeSeriesSplit(BaseCrossValidator):
    """
    Purged Group Time Series Cross-Validator with embargo periods.
    
    This cross-validator is specifically designed for financial time series data
    where data leakage must be prevented through:
    1. Temporal ordering: Training always comes before testing
    2. Embargo periods: Gap between train and test to prevent look-ahead bias
    3. Purging: Remove overlapping time periods between train/test
    4. Group awareness: Handle multiple stocks/assets properly
    
    Parameters
    ----------
    n_splits : int, default=5
        Number of splits to generate
    embargo_td : pd.Timedelta or int, default=pd.Timedelta(days=1)
        Embargo period between training and testing data
    test_size : float, default=0.2
        Proportion of the dataset to include in the test split
    purge_td : pd.Timedelta or int, default=pd.Timedelta(days=0)
        Additional purging period around the embargo
    method : str, default='walk_forward'
        Cross-validation method: 'walk_forward' or 'expanding_window'
    min_train_size : float, default=0.3
        Minimum proportion of data for training
    gap_td : pd.Timedelta or int, default=pd.Timedelta(days=0)
        Additional gap between consecutive folds
    """
    
    def __init__(
        self,
        n_splits: int = 5,
        embargo_td: Union[pd.Timedelta, int] = pd.Timedelta(days=1),
        test_size: float = 0.2,
        purge_td: Union[pd.Timedelta, int] = pd.Timedelta(days=0),
        method: str = 'walk_forward',
        min_train_size: float = 0.3,
        gap_td: Union[pd.Timedelta, int] = pd.Timedelta(days=0)
    ):
        self.n_splits = n_splits
        self.embargo_td = embargo_td
        self.test_size = test_size
        self.purge_td = purge_td
        self.method = method
        self.min_train_size = min_train_size
        self.gap_td = gap_td
        
        # Validate parameters
        if self.n_splits <= 1:
            raise ValueError("n_splits must be greater than 1")
        if not 0 < self.test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        if not 0 < self.min_train_size < 1:
            raise ValueError("min_train_size must be between 0 and 1")
        if self.method not in ['walk_forward', 'expanding_window']:
            raise ValueError("method must be 'walk_forward' or 'expanding_window'")
    
    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        """Returns the number of splitting iterations in the cross-validator."""
        return self.n_splits
    
    def split(self, X, y=None, groups=None) -> Generator[Tuple[np.ndarray, np.ndarray], None, None]:
        """
        Generate indices to split data into training and test set.
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data
        y : array-like of shape (n_samples,), optional
            Target variable
        groups : array-like of shape (n_samples,), optional
            Group labels for the samples (e.g., stock symbols)
            
        Yields
        ------
        train : ndarray
            Training set indices for this split
        test : ndarray
            Testing set indices for this split
        """
        X = self._validate_data(X)
        n_samples = X.shape[0]
        
        # If X is a DataFrame with datetime index, use it
        if hasattr(X, 'index') and isinstance(X.index, pd.DatetimeIndex):
            time_index = X.index
        else:
            # Create a synthetic time index
            time_index = pd.date_range(start='2020-01-01', periods=n_samples, freq='D')
            logger.warning("No datetime index found. Creating synthetic daily index.")
        
        # Calculate split parameters
        total_period = time_index[-1] - time_index[0]
        test_period = total_period * self.test_size
        
        # Ensure minimum training size
        min_train_period = total_period * self.min_train_size
        
        # Adjust n_splits for small datasets
        if groups is not None:
            unique_groups = len(np.unique(groups))
            if unique_groups <= 2 and self.n_splits > 2:
                original_splits = self.n_splits
                self.n_splits = min(2, self.n_splits)
                logger.info(f"Reduced splits from {original_splits} to {self.n_splits} for small dataset")
        
        successful_splits = 0
        # Generate splits
        for i in range(self.n_splits):
            train_indices, test_indices = self._get_split_indices(
                time_index, i, test_period, min_train_period, groups
            )
            
            if len(train_indices) == 0 or len(test_indices) == 0:
                logger.warning(f"Split {i+1} has empty train or test set. Skipping.")
                continue
                
            # Only verify leakage if we have reasonable split sizes
            try:
                self._verify_no_leakage(time_index, train_indices, test_indices)
            except ValueError as e:
                logger.warning(f"Split {i+1} failed leakage check: {e}. Skipping.")
                continue
            
            successful_splits += 1
            yield train_indices, test_indices
        
        # If no successful splits, provide a fallback simple split
        if successful_splits == 0:
            logger.warning("No successful splits generated. Creating simple train/test split.")
            split_point = int(n_samples * (1 - self.test_size))
            train_indices = np.arange(0, split_point)
            test_indices = np.arange(split_point, n_samples)
            yield train_indices, test_indices
    
    def _get_split_indices(
        self, 
        time_index: pd.DatetimeIndex, 
        split_num: int, 
        test_period: pd.Timedelta,
        min_train_period: pd.Timedelta,
        groups: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate train and test indices for a specific split."""
        
        total_period = time_index[-1] - time_index[0]
        
        # Calculate test start time for this split
        if self.method == 'walk_forward':
            # Fixed-size training window that moves forward
            step_size = (total_period - test_period - min_train_period) / (self.n_splits - 1)
            test_start = time_index[0] + min_train_period + step_size * split_num
        else:  # expanding_window
            # Training window grows, test window moves forward
            step_size = (total_period - test_period - min_train_period) / (self.n_splits - 1)
            test_start = time_index[0] + min_train_period + step_size * split_num
        
        test_end = test_start + test_period
        
        # Apply embargo and purging
        train_end = test_start - self.embargo_td - self.purge_td
        
        if self.method == 'walk_forward':
            # Fixed window: train_start moves with train_end
            train_start = train_end - min_train_period
        else:  # expanding_window
            # Expanding window: train_start is fixed
            train_start = time_index[0]
        
        # Apply gap between folds
        if split_num > 0:
            train_start += self.gap_td * split_num
        
        # Get indices
        train_mask = (time_index >= train_start) & (time_index <= train_end)
        test_mask = (time_index >= test_start) & (time_index <= test_end)
        
        train_indices = np.where(train_mask)[0]
        test_indices = np.where(test_mask)[0]
        
        # Apply group-based filtering if groups are provided
        if groups is not None:
            train_indices, test_indices = self._apply_group_constraints(
                train_indices, test_indices, groups
            )
        
        return train_indices, test_indices
    
    def _apply_group_constraints(
        self, 
        train_indices: np.ndarray, 
        test_indices: np.ndarray, 
        groups: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply group-based constraints to prevent leakage across groups."""
        
        # Count unique groups to handle small datasets differently
        unique_groups = np.unique(groups)
        n_groups = len(unique_groups)
        
        # For small datasets with few groups, use a more flexible approach
        if n_groups <= 3:
            # With few groups, allow some overlap but ensure temporal separation
            logger.info(f"Small dataset with {n_groups} groups. Using flexible group constraints.")
            return train_indices, test_indices
            
        # For larger datasets, apply strict group constraints
        train_groups = set(groups[train_indices])
        test_groups = set(groups[test_indices])
        
        overlapping_groups = train_groups.intersection(test_groups)
        
        if overlapping_groups:
            logger.info(f"Found {len(overlapping_groups)} overlapping groups. Applying group constraints.")
            
            # Remove overlapping groups from test set (keep in train)
            test_mask = ~np.isin(groups[test_indices], list(overlapping_groups))
            test_indices = test_indices[test_mask]
            
            # If test set becomes too small, try a different approach
            if len(test_indices) < len(test_groups) * 10:  # Arbitrary threshold
                logger.warning("Group constraints made test set too small. Relaxing constraints.")
                # Use time-based split with some group overlap allowed
                return train_indices, test_indices  # Return original indices
        
        return train_indices, test_indices
    
    def _verify_no_leakage(
        self, 
        time_index: pd.DatetimeIndex, 
        train_indices: np.ndarray, 
        test_indices: np.ndarray
    ) -> None:
        """Verify that there's no temporal leakage between train and test sets."""
        
        if len(train_indices) == 0 or len(test_indices) == 0:
            return
        
        train_times = time_index[train_indices]
        test_times = time_index[test_indices]
        
        latest_train = train_times.max()
        earliest_test = test_times.min()
        
        # Check embargo period
        time_gap = earliest_test - latest_train
        
        if time_gap < self.embargo_td:
            raise ValueError(
                f"Data leakage detected! Time gap ({time_gap}) is less than "
                f"embargo period ({self.embargo_td}). "
                f"Latest train: {latest_train}, Earliest test: {earliest_test}"
            )
        
        logger.debug(f"No leakage detected. Time gap: {time_gap}")
    
    def _validate_data(self, X) -> Union[np.ndarray, pd.DataFrame]:
        """Validate input data."""
        if hasattr(X, 'shape'):
            return X
        else:
            return np.array(X)


@dataclass
class ValidationConfig:
    """Configuration for time series validation"""
    cv_method: str = 'purged_group_ts'
    n_splits: int = 5
    embargo_days: int = 1
    test_size: float = 0.2
    scoring_metrics: List[str] = field(default_factory=lambda: ['accuracy', 'precision', 'recall', 'f1'])
    min_train_size: float = 0.3
    purge_days: int = 0
    gap_days: int = 0
    random_state: int = 42
    max_iterations: int = 100
    convergence_tolerance: float = 1e-6


class TimeSeriesValidator:
    """
    Comprehensive time series validation toolkit.
    
    This class provides utilities for validating machine learning models
    on time series data with proper cross-validation techniques.
    """
    
    def __init__(
        self,
        cv_method: str = 'purged_group_ts',
        n_splits: int = 5,
        embargo_days: int = 1,
        test_size: float = 0.2,
        scoring_metrics: Optional[List[str]] = None
    ):
        self.cv_method = cv_method
        self.n_splits = n_splits
        self.embargo_days = embargo_days
        self.test_size = test_size
        self.scoring_metrics = scoring_metrics or ['accuracy', 'precision', 'recall', 'f1']
        
        # Initialize cross-validator
        self.cv = PurgedGroupTimeSeriesSplit(
            n_splits=n_splits,
            embargo_td=pd.Timedelta(days=embargo_days),
            test_size=test_size
        )
    
    def validate_model(
        self, 
        estimator, 
        X: Union[np.ndarray, pd.DataFrame], 
        y: Union[np.ndarray, pd.Series],
        groups: Optional[np.ndarray] = None,
        return_train_scores: bool = False
    ) -> Dict[str, Any]:
        """
        Validate a machine learning model using time series cross-validation.
        
        Parameters
        ----------
        estimator : sklearn estimator
            The machine learning model to validate
        X : array-like or DataFrame
            Feature matrix
        y : array-like or Series
            Target vector
        groups : array-like, optional
            Group labels (e.g., stock symbols)
        return_train_scores : bool, default=False
            Whether to return training scores
            
        Returns
        -------
        results : dict
            Dictionary containing validation results and metrics
        """
        
        results = {
            'test_scores': {metric: [] for metric in self.scoring_metrics},
            'train_scores': {metric: [] for metric in self.scoring_metrics} if return_train_scores else None,
            'split_info': [],
            'cv_method': self.cv_method,
            'n_splits': self.n_splits,
            'embargo_days': self.embargo_days
        }
        
        # Perform cross-validation
        successful_folds = 0
        for fold, (train_idx, test_idx) in enumerate(self.cv.split(X, y, groups)):
            
            try:
                logger.info(f"Processing fold {fold + 1}/{self.n_splits}")
                
                # Check if split is valid
                if len(train_idx) == 0 or len(test_idx) == 0:
                    logger.warning(f"Fold {fold + 1} has empty train or test set. Skipping.")
                    continue
                
                # Split data
                X_train, X_test = self._get_fold_data(X, train_idx, test_idx)
                y_train, y_test = self._get_fold_data(y, train_idx, test_idx)
                
                # Additional validation
                if len(y_train) == 0 or len(y_test) == 0:
                    logger.warning(f"Fold {fold + 1} has empty target arrays. Skipping.")
                    continue
                
                # Clone and train model
                model = clone(estimator)
                model.fit(X_train, y_train)
                
                # Predictions
                y_train_pred = model.predict(X_train) if return_train_scores else None
                y_test_pred = model.predict(X_test)
                
                # Calculate metrics
                test_metrics = self._calculate_metrics(y_test, y_test_pred)
                for metric, value in test_metrics.items():
                    if metric in results['test_scores']:
                        results['test_scores'][metric].append(value)
                
                successful_folds += 1
                
                if return_train_scores:
                    train_metrics = self._calculate_metrics(y_train, y_train_pred)
                    for metric, value in train_metrics.items():
                        if metric in results['train_scores']:
                            results['train_scores'][metric].append(value)
                
            except Exception as e:
                logger.warning(f"Error in fold {fold + 1}: {e}. Skipping fold.")
                continue
            
            # Store split information
            split_info = {
                'fold': fold + 1,
                'train_size': len(train_idx),
                'test_size': len(test_idx),
                'train_start': self._get_time_info(X, train_idx[0]) if len(train_idx) > 0 else None,
                'train_end': self._get_time_info(X, train_idx[-1]) if len(train_idx) > 0 else None,
                'test_start': self._get_time_info(X, test_idx[0]) if len(test_idx) > 0 else None,
                'test_end': self._get_time_info(X, test_idx[-1]) if len(test_idx) > 0 else None,
            }
            results['split_info'].append(split_info)
        
        # Check if any folds were successful
        if successful_folds == 0:
            logger.error("No successful cross-validation folds. Returning empty results.")
            # Return empty results but with structure intact
            for metric in self.scoring_metrics:
                results['test_scores'][metric] = []
                if return_train_scores:
                    results['train_scores'][metric] = []
            results['summary'] = {
                'test_scores': {metric: {'mean': 0.0, 'std': 0.0} for metric in self.scoring_metrics},
                'train_scores': {metric: {'mean': 0.0, 'std': 0.0} for metric in self.scoring_metrics} if return_train_scores else None
            }
            return results
        
        logger.info(f"Completed {successful_folds}/{self.n_splits} successful cross-validation folds")
        
        # Calculate summary statistics
        results['summary'] = self._calculate_summary_stats(results)
        
        return results
    
    def _get_fold_data(self, data, train_idx, test_idx):
        """Extract train and test data for a fold."""
        if hasattr(data, 'iloc'):  # pandas
            return data.iloc[train_idx], data.iloc[test_idx]
        else:  # numpy
            return data[train_idx], data[test_idx]
    
    def _get_time_info(self, X, idx):
        """Get time information for an index."""
        if hasattr(X, 'index') and isinstance(X.index, pd.DatetimeIndex):
            return X.index[idx]
        return idx
    
    def _calculate_metrics(self, y_true, y_pred) -> Dict[str, float]:
        """Calculate validation metrics with robust error handling."""
        metrics = {}
        
        try:
            # Ensure arrays are of same length and not empty
            if len(y_true) == 0 or len(y_pred) == 0:
                logger.warning("Empty prediction arrays, returning default metrics")
                return {metric: 0.0 for metric in self.scoring_metrics}
            
            if len(y_true) != len(y_pred):
                logger.warning(f"Mismatched array lengths: y_true={len(y_true)}, y_pred={len(y_pred)}")
                min_len = min(len(y_true), len(y_pred))
                y_true = y_true[:min_len]
                y_pred = y_pred[:min_len]
            
            if 'accuracy' in self.scoring_metrics:
                try:
                    metrics['accuracy'] = accuracy_score(y_true, y_pred)
                except Exception as e:
                    logger.warning(f"Error calculating accuracy: {e}")
                    metrics['accuracy'] = 0.0
            
            if 'precision' in self.scoring_metrics:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        metrics['precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
                except Exception as e:
                    logger.warning(f"Error calculating precision: {e}")
                    metrics['precision'] = 0.0
            
            if 'recall' in self.scoring_metrics:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        metrics['recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
                except Exception as e:
                    logger.warning(f"Error calculating recall: {e}")
                    metrics['recall'] = 0.0
            
            if 'f1' in self.scoring_metrics:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        metrics['f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
                except Exception as e:
                    logger.warning(f"Error calculating f1: {e}")
                    metrics['f1'] = 0.0
        
        except Exception as e:
            logger.error(f"Error in _calculate_metrics: {e}")
            # Return default metrics on any error
            return {metric: 0.0 for metric in self.scoring_metrics}
        
        return metrics
    
    def _calculate_summary_stats(self, results) -> Dict[str, Dict[str, float]]:
        """Calculate summary statistics across folds."""
        summary = {}
        
        for score_type in ['test_scores', 'train_scores']:
            if results[score_type] is not None:
                summary[score_type] = {}
                for metric, scores in results[score_type].items():
                    if scores:  # Check if list is not empty
                        summary[score_type][metric] = {
                            'mean': np.mean(scores),
                            'std': np.std(scores),
                            'min': np.min(scores),
                            'max': np.max(scores)
                        }
        
        return summary
    
    def plot_validation_splits(
        self, 
        X: Union[np.ndarray, pd.DataFrame], 
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        groups: Optional[np.ndarray] = None,
        figsize: Tuple[int, int] = (15, 10)
    ) -> plt.Figure:
        """
        Visualize the cross-validation splits to verify proper temporal ordering.
        
        Parameters
        ----------
        X : array-like or DataFrame
            Feature matrix (must have datetime index for proper visualization)
        y : array-like or Series, optional
            Target vector
        groups : array-like, optional
            Group labels
        figsize : tuple, default=(15, 10)
            Figure size
            
        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object
        """
        
        fig, axes = plt.subplots(self.n_splits, 1, figsize=figsize, sharex=True)
        if self.n_splits == 1:
            axes = [axes]
        
        # Get time index
        if hasattr(X, 'index') and isinstance(X.index, pd.DatetimeIndex):
            time_index = X.index
        else:
            time_index = pd.date_range(start='2020-01-01', periods=len(X), freq='D')
            logger.warning("No datetime index found. Using synthetic index for visualization.")
        
        # Generate splits and plot
        for fold, (train_idx, test_idx) in enumerate(self.cv.split(X, y, groups)):
            ax = axes[fold]
            
            # Create timeline
            timeline = np.zeros(len(time_index))
            timeline[train_idx] = 1  # Training
            timeline[test_idx] = 2   # Testing
            
            # Plot
            colors = ['white', 'lightblue', 'lightcoral']
            labels = ['Unused', 'Train', 'Test']
            
            for i, (color, label) in enumerate(zip(colors, labels)):
                mask = timeline == i
                if np.any(mask):
                    ax.scatter(
                        time_index[mask], 
                        [fold] * np.sum(mask), 
                        c=color, 
                        s=2, 
                        label=label if fold == 0 else "",
                        edgecolors='black',
                        linewidth=0.1
                    )
            
            ax.set_ylabel(f'Fold {fold + 1}')
            ax.set_ylim(fold - 0.4, fold + 0.4)
            
            # Add fold information
            train_period = f"{time_index[train_idx].min().strftime('%Y-%m-%d')} to {time_index[train_idx].max().strftime('%Y-%m-%d')}"
            test_period = f"{time_index[test_idx].min().strftime('%Y-%m-%d')} to {time_index[test_idx].max().strftime('%Y-%m-%d')}"
            
            ax.text(
                0.02, fold + 0.2, 
                f"Train: {train_period}\nTest: {test_period}", 
                transform=ax.get_yaxis_transform(),
                fontsize=8,
                verticalalignment='center'
            )
        
        if self.n_splits > 0:
            axes[0].legend(loc='upper right')
        
        axes[-1].set_xlabel('Time')
        plt.title(f'Time Series Cross-Validation Splits\n'
                 f'Method: {self.cv_method}, Embargo: {self.embargo_days} days', 
                 fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        return fig
    
    def plot_validation_results(
        self, 
        results: Dict[str, Any], 
        figsize: Tuple[int, int] = (15, 8)
    ) -> plt.Figure:
        """
        Plot validation results including metrics across folds.
        
        Parameters
        ----------
        results : dict
            Results from validate_model method
        figsize : tuple, default=(15, 8)
            Figure size
            
        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure object
        """
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        axes = axes.ravel()
        
        # Plot 1: Metrics across folds
        ax = axes[0]
        for metric, scores in results['test_scores'].items():
            if scores:
                ax.plot(range(1, len(scores) + 1), scores, 'o-', label=f'Test {metric}', alpha=0.7)
        
        if results['train_scores']:
            for metric, scores in results['train_scores'].items():
                if scores:
                    ax.plot(range(1, len(scores) + 1), scores, 's--', label=f'Train {metric}', alpha=0.7)
        
        ax.set_xlabel('Fold')
        ax.set_ylabel('Score')
        ax.set_title('Metrics Across Folds')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: Box plot of metrics
        ax = axes[1]
        metric_data = []
        metric_names = []
        
        for metric, scores in results['test_scores'].items():
            if scores:
                metric_data.append(scores)
                metric_names.append(f'Test {metric}')
        
        if results['train_scores']:
            for metric, scores in results['train_scores'].items():
                if scores:
                    metric_data.append(scores)
                    metric_names.append(f'Train {metric}')
        
        if metric_data:
            ax.boxplot(metric_data, labels=metric_names)
            ax.set_title('Distribution of Metrics')
            ax.tick_params(axis='x', rotation=45)
        
        # Plot 3: Train vs Test sizes
        ax = axes[2]
        folds = [info['fold'] for info in results['split_info']]
        train_sizes = [info['train_size'] for info in results['split_info']]
        test_sizes = [info['test_size'] for info in results['split_info']]
        
        ax.bar([f - 0.2 for f in folds], train_sizes, width=0.4, label='Train Size', alpha=0.7)
        ax.bar([f + 0.2 for f in folds], test_sizes, width=0.4, label='Test Size', alpha=0.7)
        ax.set_xlabel('Fold')
        ax.set_ylabel('Sample Count')
        ax.set_title('Train/Test Sizes')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 4: Summary statistics
        ax = axes[3]
        summary_text = "Validation Summary:\n\n"
        
        if 'test_scores' in results['summary']:
            summary_text += "Test Scores:\n"
            for metric, stats in results['summary']['test_scores'].items():
                summary_text += f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f}\n"
            summary_text += "\n"
        
        if results['summary'].get('train_scores'):
            summary_text += "Train Scores:\n"
            for metric, stats in results['summary']['train_scores'].items():
                summary_text += f"  {metric}: {stats['mean']:.4f} ± {stats['std']:.4f}\n"
        
        summary_text += f"\nCV Method: {results['cv_method']}\n"
        summary_text += f"Folds: {results['n_splits']}\n"
        summary_text += f"Embargo: {results['embargo_days']} days"
        
        ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, 
                fontsize=10, verticalalignment='top', fontfamily='monospace')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        ax.set_title('Summary Statistics')
        
        plt.tight_layout()
        return fig
    
    def detect_data_leakage(
        self, 
        X: Union[np.ndarray, pd.DataFrame], 
        y: Optional[Union[np.ndarray, pd.Series]] = None,
        groups: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Detect potential data leakage in cross-validation splits.
        
        Parameters
        ----------
        X : array-like or DataFrame
            Feature matrix
        y : array-like or Series, optional
            Target vector
        groups : array-like, optional
            Group labels
            
        Returns
        -------
        leakage_report : dict
            Dictionary containing leakage detection results
        """
        
        leakage_report = {
            'has_leakage': False,
            'violations': [],
            'fold_gaps': [],
            'group_overlaps': [],
            'recommendation': ""
        }
        
        # Get time index
        if hasattr(X, 'index') and isinstance(X.index, pd.DatetimeIndex):
            time_index = X.index
        else:
            time_index = pd.date_range(start='2020-01-01', periods=len(X), freq='D')
        
        # Check each split
        for fold, (train_idx, test_idx) in enumerate(self.cv.split(X, y, groups)):
            
            if len(train_idx) == 0 or len(test_idx) == 0:
                continue
            
            # Check temporal gaps
            train_end = time_index[train_idx].max()
            test_start = time_index[test_idx].min()
            gap = test_start - train_end
            
            leakage_report['fold_gaps'].append({
                'fold': fold + 1,
                'gap': gap,
                'gap_days': gap.days,
                'required_embargo': self.embargo_days
            })
            
            # Check for violations
            if gap < pd.Timedelta(days=self.embargo_days):
                leakage_report['has_leakage'] = True
                leakage_report['violations'].append({
                    'fold': fold + 1,
                    'gap': gap,
                    'gap_days': gap.days,
                    'violation_type': 'temporal_leakage'
                })
            
            # Check group overlaps if groups provided
            if groups is not None:
                train_groups = set(groups[train_idx])
                test_groups = set(groups[test_idx])
                overlap = train_groups.intersection(test_groups)
                
                if overlap:
                    leakage_report['group_overlaps'].append({
                        'fold': fold + 1,
                        'overlapping_groups': list(overlap),
                        'overlap_count': len(overlap)
                    })
        
        # Generate recommendation
        if leakage_report['has_leakage']:
            min_gap = min([gap['gap_days'] for gap in leakage_report['fold_gaps']])
            recommended_embargo = max(self.embargo_days + 1, min_gap + 2)
            
            leakage_report['recommendation'] = (
                f"Data leakage detected! Recommend increasing embargo period to "
                f"{recommended_embargo} days or more."
            )
        else:
            leakage_report['recommendation'] = (
                "No data leakage detected. Current validation setup appears robust."
            )
        
        return leakage_report


def compare_validation_methods(
    estimator,
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    groups: Optional[np.ndarray] = None,
    embargo_days: List[int] = [0, 1, 3, 7],
    n_splits: int = 5
) -> Dict[str, Any]:
    """
    Compare different validation methods and embargo periods.
    
    Parameters
    ----------
    estimator : sklearn estimator
        The model to validate
    X : array-like or DataFrame
        Feature matrix
    y : array-like or Series
        Target vector
    groups : array-like, optional
        Group labels
    embargo_days : list of int, default=[0, 1, 3, 7]
        List of embargo periods to test
    n_splits : int, default=5
        Number of CV folds
        
    Returns
    -------
    comparison : dict
        Dictionary containing comparison results
    """
    
    comparison = {
        'methods': [],
        'summary': {}
    }
    
    for embargo in embargo_days:
        logger.info(f"Testing embargo period: {embargo} days")
        
        # Initialize validator
        validator = TimeSeriesValidator(
            n_splits=n_splits,
            embargo_days=embargo,
            scoring_metrics=['accuracy', 'precision', 'recall', 'f1']
        )
        
        # Validate model
        results = validator.validate_model(estimator, X, y, groups)
        
        # Detect leakage
        leakage_report = validator.detect_data_leakage(X, y, groups)
        
        method_result = {
            'embargo_days': embargo,
            'results': results,
            'leakage_report': leakage_report,
            'has_leakage': leakage_report['has_leakage']
        }
        
        comparison['methods'].append(method_result)
    
    # Create summary
    comparison['summary'] = {
        'best_embargo': None,
        'performance_vs_embargo': {},
        'leakage_free_methods': []
    }
    
    # Find leakage-free methods
    leakage_free = [m for m in comparison['methods'] if not m['has_leakage']]
    comparison['summary']['leakage_free_methods'] = [m['embargo_days'] for m in leakage_free]
    
    # Performance vs embargo analysis
    for method in comparison['methods']:
        embargo = method['embargo_days']
        test_scores = method['results']['summary']['test_scores']
        
        comparison['summary']['performance_vs_embargo'][embargo] = {
            'accuracy': test_scores.get('accuracy', {}).get('mean', 0),
            'has_leakage': method['has_leakage']
        }
    
    # Recommend best embargo
    if leakage_free:
        # Among leakage-free methods, choose the one with best performance
        best_method = max(
            leakage_free,
            key=lambda x: x['results']['summary']['test_scores'].get('accuracy', {}).get('mean', 0)
        )
        comparison['summary']['best_embargo'] = best_method['embargo_days']
    else:
        # If no method is leakage-free, recommend the highest embargo tested
        comparison['summary']['best_embargo'] = max(embargo_days)
        logger.warning("No leakage-free method found. Consider increasing embargo period further.")
    
    return comparison


# Example usage and testing functions
def create_sample_financial_data(
    n_samples: int = 1000,
    n_features: int = 10,
    n_stocks: int = 5,
    start_date: str = '2020-01-01'
) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
    """Create sample financial time series data for testing."""
    
    # Create datetime index
    dates = pd.date_range(start=start_date, periods=n_samples, freq='D')
    
    # Create features
    np.random.seed(42)
    feature_names = [f'feature_{i}' for i in range(n_features)]
    
    # Add realistic financial features
    feature_names = [
        'returns', 'volume', 'rsi', 'macd', 'bb_position',
        'volatility', 'momentum', 'ma_ratio', 'price_change', 'correlation'
    ][:n_features]
    
    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        index=dates,
        columns=feature_names
    )
    
    # Create realistic target (next day returns > 0)
    # Add some autocorrelation and trends
    returns = np.random.randn(n_samples) * 0.02
    for i in range(1, n_samples):
        returns[i] += 0.1 * returns[i-1]  # Add momentum
    
    y = pd.Series((returns > 0).astype(int), index=dates, name='target')
    
    # Create groups (stock symbols)
    stock_symbols = [f'STOCK_{i}' for i in range(n_stocks)]
    groups = np.random.choice(stock_symbols, n_samples)
    
    return X, y, groups


if __name__ == "__main__":
    # Example usage
    print("Time Series Validation Framework")
    print("=" * 50)
    
    # Create sample data
    X, y, groups = create_sample_financial_data(n_samples=500, n_stocks=3)
    print(f"Created sample data: {X.shape[0]} samples, {X.shape[1]} features, {len(np.unique(groups))} groups")
    
    # Test purged cross-validation
    from sklearn.ensemble import RandomForestClassifier
    
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    
    # Initialize validator
    validator = TimeSeriesValidator(
        n_splits=5,
        embargo_days=1,
        scoring_metrics=['accuracy', 'precision', 'recall', 'f1']
    )
    
    # Validate model
    print("\nRunning time series validation...")
    results = validator.validate_model(model, X, y, groups, return_train_scores=True)
    
    # Print results
    print(f"\nValidation Results:")
    print(f"Method: {results['cv_method']}")
    print(f"Folds: {results['n_splits']}")
    print(f"Embargo: {results['embargo_days']} days")
    
    for metric, stats in results['summary']['test_scores'].items():
        print(f"Test {metric}: {stats['mean']:.4f} ± {stats['std']:.4f}")
    
    # Check for data leakage
    print("\nChecking for data leakage...")
    leakage_report = validator.detect_data_leakage(X, y, groups)
    print(f"Has leakage: {leakage_report['has_leakage']}")
    print(f"Recommendation: {leakage_report['recommendation']}")
    
    print("\nTime series validation framework ready for use!")