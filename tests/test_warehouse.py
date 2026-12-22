from unittest.mock import Mock

import pandas as pd
import pytest

from shop import warehouse


def test_missing_marts_stop_publication_before_connecting(tmp_path, monkeypatch):
    monkeypatch.setattr(warehouse, "GOLD", tmp_path)
    with pytest.raises(FileNotFoundError, match="daily.*risk"):
        warehouse.run()


def test_partial_insert_cleans_staging_and_preserves_live_table():
    client = Mock()
    client.query.return_value.first_row = (1,)
    with pytest.raises(ValueError, match="expected 2 rows, found 1"):
        warehouse.replace_table(client, "daily", pd.DataFrame({"orders": [5, 8]}))
    commands = [call.args[0] for call in client.command.call_args_list]
    assert not any(sql.startswith("EXCHANGE") for sql in commands)
    assert commands[-1] == "DROP TABLE IF EXISTS retail.daily_next"
