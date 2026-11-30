"""In-memory batch limits for ParquetSink (record count and estimated payload bytes)."""

import json
import logging
import os
from typing import Any, Mapping

import orjson

DEFAULT_BATCH_MAX_SIZE = 10_000 # 10,000 records per batch
DEFAULT_BATCH_MAX_BYTES = 64 * 1024 * 1024 # 64 MiB per batch


def _stdlib_row_bytes(row: dict) -> int:
    """Estimate row weight using compact stdlib JSON (orjson fallback)."""
    payload = json.dumps(row, separators=(",", ":"), default=str).encode("utf-8")
    return len(payload)


def row_payload_bytes(row: dict) -> int:
    """Return UTF-8 byte length of a compact JSON encoding of the row (batch weight proxy)."""
    try:
        return len(orjson.dumps(row, option=orjson.OPT_NON_STR_KEYS))
    except (TypeError, ValueError):
        # orjson may reject values stdlib/json can still stringify (e.g. huge ints).
        return _stdlib_row_bytes(row)


def resolve_batch_max_size(config: Mapping[str, Any], logger: logging.Logger) -> int:
    """Record cap per drain from env or config (default 10k)."""
    default = DEFAULT_BATCH_MAX_SIZE

    env_value = os.getenv("PARQUET_BATCH_MAX_SIZE")
    if env_value:
        try:
            parsed = int(env_value)
            if parsed <= 0:
                logger.warning("Invalid PARQUET_BATCH_MAX_SIZE %r; using default %s", parsed, default)
                return default
            return parsed
        except ValueError:
            logger.warning(
                "Invalid PARQUET_BATCH_MAX_SIZE %r; using config/default",
                env_value,
            )

    raw = config.get("BATCH_MAX_SIZE")
    if raw is not None:
        parsed = int(raw)
        if parsed <= 0:
            logger.warning("Invalid BATCH_MAX_SIZE %r; using default %s", parsed, default)
            return default
        return parsed
    return default


def resolve_batch_max_bytes(config: Mapping[str, Any], logger: logging.Logger) -> int:
    """Payload byte cap per drain from env or config (default 64 MiB; 0 disables)."""
    default = DEFAULT_BATCH_MAX_BYTES

    env_value = os.getenv("PARQUET_BATCH_MAX_BYTES")
    if env_value:
        try:
            parsed = int(env_value)
            if parsed < 0:
                logger.warning("Invalid PARQUET_BATCH_MAX_BYTES %r; using default %s", parsed, default)
                return default
            return parsed
        except ValueError:
            logger.warning(
                "Invalid PARQUET_BATCH_MAX_BYTES %r; using config/default",
                env_value,
            )

    raw = config.get("BATCH_MAX_BYTES")
    if raw is not None:
        parsed = int(raw)
        if parsed < 0:
            logger.warning("Invalid BATCH_MAX_BYTES %r; using default %s", parsed, default)
            return default
        return parsed
    return default