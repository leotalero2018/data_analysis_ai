---
name: pandas-analysis
description: Use when answering quantitative questions over CSV/Excel/JSON via the run_python tool.
when_to_use: Tabular file is loaded; user asks for aggregates, joins, trends, group-bys, or charts.
---

# Pandas Analysis

- Always read the file with the explicit path under /data/.
- Inspect dtypes and head() before computing anything; cast types if needed.
- Use df.groupby([...])[col].agg(...) for grouped aggregates. Prefer named aggregations.
- For time series, parse date columns with pd.to_datetime once at load and set as index when comparing periods.
- Never print the full dataframe; return only the result the user asked for (a number, a small table, a chart).
- Save charts to /out/ as PNG using fig.savefig(path, bbox_inches="tight", dpi=120). Return the path.
