"""Tests standard target features using the built-in SDK tests library."""

import datetime
import json

from typing import Dict, Any

import pyarrow.parquet as pq

from hotglue_singer_sdk.testing import get_standard_target_tests

from target_parquet.target import TargetParquet
from target_parquet.writers import SingletonMeta

SAMPLE_CONFIG: Dict[str, Any] = {
    # TODO: Initialize minimal target config
}


# Run standard built-in target tests from the SDK:
def test_standard_target_tests():
    """Run standard target tests from the SDK."""
    tests = get_standard_target_tests(
        TargetParquet,
        config=SAMPLE_CONFIG,
    )
    for test in tests:
        test()


def test_final_state_drains_partial_batch_before_checkpoint(tmp_path, monkeypatch):
    """A completed stream's checkpoint must only reference durable records."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PARQUET_BATCH_MAX_SIZE", "10")
    SingletonMeta._instances.clear()

    target = TargetParquet(config=SAMPLE_CONFIG)
    target._process_schema_message(
        {
            "stream": "fields",
            "schema": {
                "type": "object",
                "properties": {"id": {"type": ["integer", "null"]}},
            },
            "key_properties": ["id"],
        }
    )
    for record_id in range(5):
        target._process_record_message(
            {"stream": "fields", "record": {"id": record_id}}
        )

    target._process_state_message({"value": {"bookmarks": {"fields": {}}}})

    checkpoint = json.loads((tmp_path / "checkpoints.json").read_text())[-1]
    parquet_path = tmp_path / checkpoint["last_files"]["fields"]
    assert pq.read_table(parquet_path).num_rows == 5
    assert checkpoint["completed_streams"] == ["fields"]
