import json
import os

import pytest

from target_parquet.checkpoint import write_checkpoint
from target_parquet.target import TargetParquet
from target_parquet.writers import Writers


STREAM_A_SCHEMA = {
    "type": "SCHEMA",
    "stream": "orders",
    "schema": {
        "type": "object",
        "properties": {"id": {"type": ["integer", "null"]}},
    },
    "key_properties": ["id"],
}

STREAM_B_SCHEMA = {
    "type": "SCHEMA",
    "stream": "customers",
    "schema": {
        "type": "object",
        "properties": {"id": {"type": ["integer", "null"]}},
    },
    "key_properties": ["id"],
}


def _reset_writers() -> None:
    Writers._instances.pop(Writers, None)
    Writers._writers = {}
    Writers._schemas = {}
    Writers._batch_count = {}


@pytest.fixture(autouse=True)
def _reset_completed_streams():
    TargetParquet._completed_streams = []
    yield
    TargetParquet._completed_streams = []


def test_write_checkpoint_overwrites_single_object(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_checkpoint({"bookmarks": {"a": 1}}, {"a": "a-0.parquet"}, ["a"])
    write_checkpoint({"bookmarks": {"a": 1, "b": 2}}, {"a": "a-1.parquet"}, ["a"])
    payload = json.loads((tmp_path / "checkpoint.json").read_text())
    assert payload == {
        "state": {"bookmarks": {"a": 1, "b": 2}},
        "last_files": {"a": "a-1.parquet"},
        "completed_streams": ["a"],
    }


def test_checkpoint_on_completed_state_bookmark(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _reset_writers()
    target = TargetParquet(config={}, parse_env_config=False, validate_config=False)
    target._process_schema_message(STREAM_A_SCHEMA)
    target._process_record_message(
        {"type": "RECORD", "stream": "orders", "record": {"id": 1}}
    )
    target._process_state_message(
        {
            "type": "STATE",
            "value": {
                "bookmarks": {
                    "orders": {"replication_key": "id", "replication_key_value": 1}
                }
            },
        }
    )

    payload = json.loads((tmp_path / "checkpoint.json").read_text())
    assert payload["completed_streams"] == ["orders"]
    last_file = payload["last_files"]["orders"]
    assert last_file.endswith(".parquet")
    assert os.path.isfile(last_file)
    assert payload["state"]["bookmarks"]["orders"]["replication_key"] == "id"


def test_stream_switch_does_not_complete_stream(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _reset_writers()
    target = TargetParquet(config={}, parse_env_config=False, validate_config=False)
    target._process_schema_message(STREAM_A_SCHEMA)
    target._process_record_message(
        {"type": "RECORD", "stream": "orders", "record": {"id": 1}}
    )
    target._latest_state = {
        "bookmarks": {"orders": {"replication_key": "id", "replication_key_value": 1}}
    }
    target._process_schema_message(STREAM_B_SCHEMA)

    assert "orders" not in target._completed_streams
    assert not os.path.isfile("checkpoint.json")


def test_interim_state_does_not_write_checkpoint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _reset_writers()
    target = TargetParquet(config={}, parse_env_config=False, validate_config=False)
    target._process_schema_message(STREAM_A_SCHEMA)
    target._process_record_message(
        {"type": "RECORD", "stream": "orders", "record": {"id": 1}}
    )
    target._process_state_message(
        {
            "type": "STATE",
            "value": {
                "bookmarks": {
                    "orders": {"starting_replication_value": "x"}
                }
            },
        }
    )
    assert not os.path.isfile("checkpoint.json")


def test_endofpipe_writes_checkpoint_for_closed_stream(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _reset_writers()
    target = TargetParquet(config={}, parse_env_config=False, validate_config=False)
    target._process_schema_message(STREAM_A_SCHEMA)
    target._process_record_message(
        {"type": "RECORD", "stream": "orders", "record": {"id": 1}}
    )
    target._latest_state = {
        "bookmarks": {"orders": {"replication_key": "id", "replication_key_value": 1}}
    }
    target._process_endofpipe()

    payload = json.loads((tmp_path / "checkpoint.json").read_text())
    assert payload["completed_streams"] == ["orders"]
    assert os.path.isfile(payload["last_files"]["orders"])


def test_endofpipe_does_not_complete_stream_with_starting_marker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _reset_writers()
    target = TargetParquet(config={}, parse_env_config=False, validate_config=False)
    target._process_schema_message(STREAM_A_SCHEMA)
    target._process_record_message(
        {"type": "RECORD", "stream": "orders", "record": {"id": 1}}
    )
    target._process_state_message(
        {
            "type": "STATE",
            "value": {
                "bookmarks": {
                    "orders": {"starting_replication_value": None}
                }
            },
        }
    )
    target._process_endofpipe()

    assert "orders" not in target._completed_streams
    assert not os.path.isfile("checkpoint.json")


def test_checkpoint_flushes_records_received_after_stream_completed(tmp_path, monkeypatch):
    import pyarrow.parquet as pq

    monkeypatch.chdir(tmp_path)
    _reset_writers()
    target = TargetParquet(config={}, parse_env_config=False, validate_config=False)
    target._process_schema_message(STREAM_A_SCHEMA)
    target._process_record_message(
        {"type": "RECORD", "stream": "orders", "record": {"id": 1}}
    )
    # A child stream's partition bookmark completes after its first parent record.
    orders_bookmark = {"partitions": [{"context": {"parent": 1}, "replication_key_value": 1}]}
    target._process_state_message(
        {"type": "STATE", "value": {"bookmarks": {"orders": orders_bookmark}}}
    )
    target._process_record_message(
        {"type": "RECORD", "stream": "orders", "record": {"id": 2}}
    )
    target._process_schema_message(STREAM_B_SCHEMA)
    target._process_record_message(
        {"type": "RECORD", "stream": "customers", "record": {"id": 1}}
    )
    target._process_state_message(
        {
            "type": "STATE",
            "value": {"bookmarks": {"orders": orders_bookmark, "customers": {}}},
        }
    )

    payload = json.loads((tmp_path / "checkpoint.json").read_text())
    assert payload["completed_streams"] == ["orders", "customers"]
    orders_ids = [
        row
        for name in sorted(os.listdir("."))
        if name.startswith("orders-") and name.endswith(".parquet")
        for row in pq.read_table(name).column("id").to_pylist()
    ]
    assert sorted(orders_ids) == [1, 2]
