"""Walk-forward evaluation harness for day-ahead price forecasting.

Design follows Lago et al. (2021): recalibration, the four EPF metrics, DM tests.

Import from the submodules directly (`from epf.evaluation.runner import ...`).
This file re-exports nothing on purpose: re-exports would pull matplotlib, scipy
and statsmodels into any `import epf.evaluation`.
"""
