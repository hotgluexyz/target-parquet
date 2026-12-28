"""Parquet target class."""

from typing import Dict, List

from hotglue_singer_sdk import typing as th
from hotglue_singer_sdk.target_base import Target

from target_parquet.checkpoint import (
    is_stream_completed,
    closed_parquet_for_stream,
    write_checkpoint,
)
from target_parquet.sinks import ParquetSink
from target_parquet.writers import Writers


class TargetParquet(Target):
    """Sample target for Parquet."""

    name = "target-parquet"
    config_jsonschema = th.PropertiesList(
        th.Property(
            "filepath", th.StringType, description="The path to the target output file"
        ),
        th.Property(
            "file_naming_scheme",
            th.StringType,
            description="The scheme with which output files will be named",
        ),
    ).to_dict()
    default_sink_class = ParquetSink
    # Streams already written to checkpoint.json as completed.
    _completed_streams: List[str] = []

    def _process_state_message(self, message_dict: dict) -> None:
        super()._process_state_message(message_dict)
        bookmarks = self._latest_state.get("bookmarks") or {}
        wrote = False
        for name, bookmark in bookmarks.items():
            if not isinstance(bookmark, dict):
                continue
            # HotglueSingerSDK emits STATE after a stream finishes and removes starting_replication_value from its bookmark.
            if is_stream_completed(bookmark):
                wrote = self._complete_stream(name) or wrote
        if wrote:
            self._write_checkpoint_file()

    def _process_endofpipe(self) -> None:
        super()._process_endofpipe()
        writers = Writers()
        writers.close_all()
        # _process_endofpipe is called when tap stops sending data, because sync finished or failed.
        # Therefore reaching the end of the input does not mean every stream finished, so we still need to check for completion here
        for name in list(self._sinks_active):
            self._complete_stream(name)
        self._write_checkpoint_file()

    def _complete_stream(self, stream_name: str) -> bool:
        if stream_name in self._completed_streams:
            return False
        bookmark = (self._latest_state.get("bookmarks") or {}).get(stream_name)
        # The end of input can happen while the SDK still marks the stream as in progress.
        if isinstance(bookmark, dict) and not is_stream_completed(bookmark):
            return False
        self._flush_stream(stream_name)
        # The executor keeps a completed stream only when its parquet file exists, so do not record a stream that wrote none.
        if closed_parquet_for_stream(stream_name) is None:
            return False
        self._completed_streams.append(stream_name)
        return True

    def _flush_stream(self, stream_name: str) -> None:
        # Records left in an unfinished batch stay in memory until the input ends. Write them now so the parquet files named by the checkpoint contain every record received for this stream.
        sink = self._sinks_active.get(stream_name)
        if sink is not None:
            self.drain_one(sink)
        Writers().close_one(stream_name)

    def _write_checkpoint_file(self) -> None:
        # A child stream completes after its first parent record and keeps receiving records for later parents,
        # so flush every completed stream, not only the one that just completed.
        for name in self._completed_streams:
            self._flush_stream(name)
        # The executor reads completed_streams to decide which files to keep, last_files to check those files on S3, and state to pass bookmarks to HotglueSingerSDK.
        last_files: Dict[str, str] = {}
        completed_streams: List[str] = []
        for name in self._completed_streams:
            path = closed_parquet_for_stream(name)
            if path is None:
                continue
            last_files[name] = path
            completed_streams.append(name)
        if not completed_streams:
            return
        write_checkpoint(self._latest_state, last_files, completed_streams)


if __name__ == "__main__":
    TargetParquet.cli()
