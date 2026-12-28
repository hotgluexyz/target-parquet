"""Overwrite checkpoint.json when a stream completes.

The executor publishes this file and uses it to decide which parquet files to keep on a retry.
"""

import json
import os
from typing import Any, Dict, List, Optional

CHECKPOINT_FILENAME = "checkpoint.json"


def is_stream_completed(bookmark: Dict[str, Any]) -> bool:
    # HotglueSingerSDK writes starting_replication_value when a stream or partition starts syncing,
    # and removes it when that stream or partition finishes. The stream has completed only when
    # neither its bookmark nor any of its partitions still contains that marker.
    if "starting_replication_value" in bookmark:
        return False
    partitions = bookmark.get("partitions")
    if isinstance(partitions, list):
        for part in partitions:
            if isinstance(part, dict) and "starting_replication_value" in part:
                return False
    return True


def closed_parquet_for_stream(stream_name: str) -> Optional[str]:
    matches = [
        name
        for name in os.listdir(".")
        if os.path.isfile(name)
        and name.endswith(".parquet")
        and name.split("-", 1)[0] == stream_name
    ]
    if not matches:
        return None
    return sorted(matches)[-1]


def write_checkpoint(
    state: Dict[str, Any],
    last_files: Dict[str, str],
    completed_streams: List[str],
    path: str = CHECKPOINT_FILENAME,
) -> None:
    payload = {
        "state": state,
        "last_files": last_files,
        "completed_streams": completed_streams,
    }
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w") as handle:
        json.dump(payload, handle)
    os.replace(tmp_path, path)
