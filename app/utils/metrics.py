from typing import Dict
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report


def classification_metrics(y_true, y_pred) -> Dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision,
        'recall': recall,
        'f1': f1,
    }


def report_text(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, digits=4, zero_division=0)
