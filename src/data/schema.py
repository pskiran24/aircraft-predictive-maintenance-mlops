"""Shared schema definitions for C-MAPSS data."""
FEATURE_COLUMNS = (
    [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)
IDENTIFIER_COLUMNS = ["unit_id", "cycle"]
ALL_COLUMNS = IDENTIFIER_COLUMNS + FEATURE_COLUMNS
