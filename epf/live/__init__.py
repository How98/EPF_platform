"""The deployed service: the daily day-ahead job (`daily`), the quarter-hourly
imbalance job (`quarter`, with `serve`, `dispatch`, `drift` on the `tables` of the
forecasts database) and its model subprocess (`models`). run.py schedules them;
the scripts of the same names are CLI shims.

Loggers are named for the job ("daily_update", "imbalance_update", "imbalance_live"),
not `__name__`: setup_logging holds the `epf` tree at WARNING and the jobs narrate
one INFO line per step.
"""
