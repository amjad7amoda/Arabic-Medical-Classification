"""Classify Arabic medical questions with the project's BERT ensemble."""

from .classifier import Classifier, Prediction, Score

__all__ = ["Classifier", "Prediction", "Score"]
__version__ = "1.0.0"
