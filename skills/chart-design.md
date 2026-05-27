---
name: chart-design
description: Use when producing any chart (matplotlib or plotly) as part of an analysis.
when_to_use: A turn will end with a visualization rather than (or in addition to) a number.
---

# Chart Design

- One chart per question. If you need two views, make two charts.
- Title states the question being answered, not the columns plotted.
- Axes: short label + units. Format large numbers (1.2k, 3.4M).
- Legends only if there are >1 series. Place inside the axes when there's room.
- Sort categorical axes by value when ranking matters; alphabetically only when the user is scanning.
- Save: fig.savefig("/out/chart_<slug>.png", bbox_inches="tight", dpi=120).
