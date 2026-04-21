from __future__ import annotations

import pandas as pd


def missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame({
        "column": df.columns,
        "missing_pct": [float(df[c].isna().mean()) for c in df.columns],
    })
    return report.sort_values("missing_pct", ascending=False).reset_index(drop=True)
