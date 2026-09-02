"""Walk-forward evaluation harness for day-ahead price forecasting.

Design follows Lago et al. (2021): recalibration, the four EPF metrics, DM tests.

Import from the submodules directly (`from epf.evaluation.runner import ...`).
This file deliberately re-exports nothing: the old `__all__` block pulled in
matplotlib, scipy and statsmodels on any `import epf.evaluation`, and had no
consumers.
"""
