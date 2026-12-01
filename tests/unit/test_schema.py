from src.data.schema import ALL_COLUMNS

def test_cmapps_schema_has_26_columns():
    assert len(ALL_COLUMNS) == 26
    assert ALL_COLUMNS[0] == "unit_id"
    assert ALL_COLUMNS[1] == "cycle"
