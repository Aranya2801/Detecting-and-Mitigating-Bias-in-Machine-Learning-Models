"""biasaudit: measuring and reducing group bias in binary classifiers."""

from .metrics import bootstrap_ci, fairness_summary, group_table

__version__ = "0.2.0"
__all__ = ["fairness_summary", "group_table", "bootstrap_ci"]
