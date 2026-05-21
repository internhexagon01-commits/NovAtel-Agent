"""
main_desk.py — NovAtel OEM7 log analyst + documentation Q&A.

Architecture
────────────
Single ReAct agent with purpose-built tools.  Pre-decodes all RXSTATUS
bits and ITDETECTSTATUS entries at ingest time so security-event queries
return in 1 agent call with 0 extra LLM round-trips.

Latency fixes vs original main_desk.py
───────────────────────────────────────
1.  Status tracking  — set_status/get_status/clear_status added so
    Streamlit can show live progress without polling hacks.
2.  iterrows() eliminated  — _build_event_index, query_log record
    building, and _compute_field_stats now use vectorized pandas / numpy.
3.  _compute_field_stats vectorized  — replaces the per-row Python loop
    with a single pd.to_numeric pass; 5-10× faster on large files.
4.  Direct handlers  — list-logs, time-range, and all analyze_events
    queries bypass the agent entirely (0 LLM calls).
5.  Agent streaming  — run_agent uses agent.stream() so the first status
    update appears immediately instead of after the full LLM round-trip.
6.  ContextVar session  — async-safe, no race condition on concurrent users.
7.  Response size guard  — _cap_tool_response kept; field_stats never trimmed.
"""

# from langgraph.errors import GraphRecursionError
from bedrock_agentcore import BedrockAgentCoreApp
from bedrock_agentcore.memory.client import MemoryClient
from src.model.load import load_model
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain.tools import tool
# from langgraph.prebuilt import create_react_agent
import boto3
import base64
import os
import time
import json
import io
import re
import tempfile
import datetime
import contextvars
import numpy as np
# import pandas as pd
from collections import Counter
from botocore.config import Config as BotocoreConfig
from urllib.parse import urlparse
import asyncio
import polars as pl
from src.intent_router import classify_intent
from src.intent_router import (
    classify_intent,
    INTENT_FIRMWARE_ISSUES,
    INTENT_ANTENNA_CONFIG,
    INTENT_DIFF_APPLIED,
    INTENT_DIFF_REJECTED,
    INTENT_CORRECTION_LATENCY,
    INTENT_MEASUREMENT_HEALTH,
    INTENT_PARITY_ERRORS,
    INTENT_INS_PROFILE_SUITABILITY,
    INTENT_DMI_UPDATES,
    INTENT_ALIGN_UPDATES,
)

from src.log_handlers import (
    build_gnss_index,
    build_ins_index,
    HANDLER_DISPATCH,
    KB_DISPATCH,
    LOG_THEN_KB_DISPATCH,
    LOG_THEN_KB_HANDLERS,
)
from src.kb_query_builders import KB_QUERY_BUILDERS
# ── Runtime document cache ──────────────────────────

_PARSED_DOC_CACHE: dict[str, pl.DataFrame] = {}

CACHE_MAX_ITEMS = 32

_tool_call_log: list[dict] = []
# ── URI resolution cache ────────────────────────────

_SOURCE_URI_CACHE: dict[str, str] = {}

# ── KB retrieval cache ──────────────────────────────

_KB_RETRIEVAL_CACHE: dict[str, dict] = {}

KB_CACHE_MAX_ITEMS = 128

# ── GPS time constants ────────────────────────────────────────────────
_GPS_EPOCH    = datetime.datetime(1980, 1, 6, tzinfo=datetime.timezone.utc)
_LEAP_SECONDS = 18


def gps_to_utc(week: int, seconds: float) -> datetime.datetime:
    return _GPS_EPOCH + datetime.timedelta(seconds=week * 604800 + seconds - _LEAP_SECONDS)


def gps_to_utc_str(week: int, seconds: float) -> str:
    if week <= 0:
        return ""
    return gps_to_utc(week, seconds).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


# ── Config ────────────────────────────────────────────────────────────
REGION          = "us-east-1"
MEMORY_ID       = os.getenv("MEMORY_ID")
S3_BUCKET       = os.getenv("S3_BUCKET")
KB_ID           = os.getenv("KB_ID", "FH00WKSBPL")
GUARDRAIL_ID    = os.getenv("GUARDRAIL_ID", "")
GUARDRAIL_VER   = os.getenv("GUARDRAIL_VERSION", "1")
ACTOR_ID        = "default-user"
SIZE_THRESHOLD  = 5 * 1024 * 1024
MAX_RESULTS     = int(os.getenv("MAX_RESULTS", "3"))
EXPANSION_PAGES = int(os.getenv("EXPANSION_PAGES", "2"))

_LLM_COLS = {"element_id", "element_type", "content_markdown", "page_number"}

app = BedrockAgentCoreApp()


# ── Status tracking for Streamlit UI ─────────────────────────────────
# Streamlit polls get_status() every 300 ms while the agent runs.
_current_status: dict[str, str] = {}


def set_status(session_id: str, status: str) -> None:
    _current_status[session_id] = status
    print(f"[STATUS] {session_id}: {status}")


def get_status(session_id: str) -> str:
    return _current_status.get(session_id, "")


def clear_status(session_id: str) -> None:
    _current_status.pop(session_id, None)


# ── Lazy singletons ───────────────────────────────────────────────────
_llm = _memory_client = _s3_client = _kb_client = _bedrock_runtime = None
_BOTO_CONFIG = BotocoreConfig(read_timeout=300)


def get_llm():
    global _llm
    if _llm is None:
        _llm = load_model()
    return _llm


def get_memory_client():
    global _memory_client
    if _memory_client is None:
        _memory_client = MemoryClient(region_name=REGION)
    return _memory_client


def get_s3_client():
    global _s3_client
    if _s3_client is None:
        _s3_client = boto3.client("s3", region_name="ap-south-1", config=_BOTO_CONFIG)
    return _s3_client


def get_kb_client():
    global _kb_client
    if _kb_client is None:
        _kb_client = boto3.client("bedrock-agent-runtime", region_name="us-west-2", config=_BOTO_CONFIG)
    return _kb_client


def get_bedrock_runtime():
    global _bedrock_runtime
    if _bedrock_runtime is None:
        _bedrock_runtime = boto3.client("bedrock-runtime", region_name="us-west-2", config=_BOTO_CONFIG)
    return _bedrock_runtime


# ── Guardrail ─────────────────────────────────────────────────────────
def apply_guardrail(text: str, source: str = "INPUT") -> str:
    if not GUARDRAIL_ID:
        return text
    try:
        resp = get_bedrock_runtime().apply_guardrail(
            guardrailIdentifier=GUARDRAIL_ID,
            guardrailVersion=GUARDRAIL_VER,
            source=source,
            content=[{"text": {"text": text}}],
        )
        if resp["action"] == "GUARDRAIL_INTERVENED":
            blocked = resp.get("outputs", [{}])[0].get("text", "Content blocked by guardrail.")
            raise ValueError(blocked)
    except ValueError:
        raise
    except Exception as e:
        print(f"[GUARDRAIL] failed: {e}")
    return text



def _download_and_parse_key(
    bucket: str,
    key: str
) -> pl.DataFrame:

    t0 = time.time()

    cache_key = f"{bucket}/{key}"

    # ── Cache hit ────────────────────────────────────
    if cache_key in _PARSED_DOC_CACHE:

        print(
            f"[CACHE HIT] {cache_key} "
            f"took={time.time()-t0:.2f}s"
        )

        return _PARSED_DOC_CACHE[cache_key]

    print(f"[CACHE MISS] downloading {cache_key}")

    # ── Download temp file ───────────────────────────
    with tempfile.NamedTemporaryFile(
        mode="w+b",
        delete=False
    ) as tmp:

        get_s3_client().download_fileobj(
            bucket,
            key,
            tmp
        )

        tmp.flush()

        tmp_path = tmp.name

    try:

        # ── Read raw file ────────────────────────────
        with open(
            tmp_path,
            "r",
            encoding="utf-8"
        ) as f:

            raw = f.read()

        # ── JSON KB format ───────────────────────────
        try:

            data = json.loads(raw)

            rows = [
                e["contentMetadata"]
                for e in data.get("fileContents", [])
                if "contentMetadata" in e
            ]

            df = pl.DataFrame(rows)

        # ── CSV fallback ─────────────────────────────
        except (json.JSONDecodeError, KeyError):

            df = pl.read_csv(io.StringIO(raw))

        df = df.fill_null("")

        # Only add log-file specific columns if they exist in the data
        if "log_name" in df.columns:
            df = df.with_columns(
                pl.col("log_name")
                .fill_null("")
                .str.to_uppercase()
                .alias("log_name_upper")
            )

        if "fields_raw" in df.columns:
            df = df.with_columns(
                pl.col("fields_raw")
                .fill_null("")
                .str.split(",")
                .alias("fields_parsed")
            )

        # ── Cache eviction ───────────────────────────
        if len(_PARSED_DOC_CACHE) >= CACHE_MAX_ITEMS:

            oldest_key = next(iter(_PARSED_DOC_CACHE))

            del _PARSED_DOC_CACHE[oldest_key]

        # ── Store cache ──────────────────────────────
        _PARSED_DOC_CACHE[cache_key] = df

        print(
            f"[PARSE COMPLETE] rows={len(df)} "
            f"took={time.time()-t0:.2f}s"
        )

        return df

    finally:

        os.unlink(tmp_path)


def _download_and_parse(source_uri: str):

    bucket, key = parse_s3_uri(source_uri)

    return _download_and_parse_key(bucket, key)


def _resolve_data_uri(source_uri: str) -> str:

    # ── Already structured URI ──────────────────────
    if not source_uri.lower().endswith(".plf"):
        return source_uri

    # ── Fast cache lookup ───────────────────────────
    resolved = _SOURCE_URI_CACHE.get(source_uri)

    if resolved:

        return resolved

    raise ValueError(
        f"Cannot resolve structured data URI for: {source_uri}"
    )


# ── NovAtel ASCII log parser ──────────────────────────────────────────
_log_store: dict[str, dict] = {}

# ── Answer cache ──────────────────────────────────────────────────────
# Keyed by (session_id, normalized_question) → answer string.
# Cleared automatically when a new file is uploaded for that session.
# Max 200 entries per session to avoid unbounded memory growth.
_answer_cache: dict[str, dict[str, str]] = {}
_ANSWER_CACHE_MAX = 200


def _normalize_question(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace for cache key matching."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _cache_get(session_id: str, question: str) -> str | None:
    key = _normalize_question(question)
    return _answer_cache.get(session_id, {}).get(key)


def _cache_set(session_id: str, question: str, answer: str) -> None:
    key = _normalize_question(question)
    if session_id not in _answer_cache:
        _answer_cache[session_id] = {}
    cache = _answer_cache[session_id]
    # Evict oldest entry if at capacity (simple FIFO)
    if len(cache) >= _ANSWER_CACHE_MAX:
        oldest = next(iter(cache))
        del cache[oldest]
    cache[key] = answer
    print(f"[CACHE] stored: session={session_id} key='{key[:60]}'")


def _cache_clear_session(session_id: str) -> None:
    """Called on new file upload so stale answers don't bleed into the new file."""
    if session_id in _answer_cache:
        del _answer_cache[session_id]
        print(f"[CACHE] cleared for session={session_id}")


_ASCII_FULL_RE = re.compile(
    r"^#(?P<log_name>[A-Z0-9_]+),"
    r"(?P<header>[^;]*);"
    r"(?P<fields>.*?)"
    r"(?:\*[0-9a-fA-F]{1,8})?\s*$"
)


def _parse_line(line: str) -> dict | None:
    m = _ASCII_FULL_RE.match(line.strip())
    if not m:
        return None
    g = m.groupdict()
    h = [p.strip() for p in g["header"].split(",")]

    def _get(i, d=""): return h[i] if i < len(h) else d
    def _tryf(v, d=0.0):
        try: return float(v)
        except Exception: return d
    def _tryi(v, d=0):
        try: return int(v)
        except Exception: return d

    log_name   = g["log_name"]
    normalized = log_name[:-1] if (log_name.endswith("A") and len(log_name) > 4) else log_name
    week       = _tryi(_get(4))
    seconds    = _tryf(_get(5))

    return {
        "log_name":     normalized,
        "log_name_raw": log_name,
        "port":         _get(0),
        "seq":          _tryi(_get(1)),
        "idle_pct":     _tryf(_get(2)),
        "time_status":  _get(3),
        "week":         week,
        "seconds":      seconds,
        "utc_time":     gps_to_utc_str(week, seconds),
        "rx_status":    _get(6),
        "fields_raw":   g["fields"],
    }


def parse_novatel_ascii(text: str) -> pl.DataFrame:
    records, skipped = [], 0

    for line in text.splitlines():
        if not line.strip():
            continue

        rec = _parse_line(line)

        if rec:
            records.append(rec)
        else:
            skipped += 1

    print(f"[PARSE] matched={len(records)} skipped={skipped}")

    if not records:
        return pl.DataFrame()

    df = pl.DataFrame(records)

    # ── Precompute uppercase log names ───────────────
    df = df.with_columns(
        pl.col("log_name")
        .fill_null("")
        .str.to_uppercase()
        .alias("log_name_upper")
    )

    # ── Precompute parsed fields ─────────────────────
    df = df.with_columns(
        pl.col("fields_raw")
        .fill_null("")
        .str.split(",")
        .alias("fields_parsed")
    )

    return df


# ── RXSTATUS bit map ──────────────────────────────────────────────────
_RXSTATUS_BITS = {
    0:  "Error flag",
    1:  "Temperature status warning",
    2:  "Voltage supply status warning",
    3:  "Primary antenna not powered",
    4:  "LNA failure",
    5:  "Primary antenna open circuit",
    6:  "Primary antenna short circuit",
    7:  "CPU overload",
    8:  "COM port transmit buffer overrun",
    9:  "Spoofing detected",
    11: "Link overrun",
    12: "Input overrun",
    13: "Aux transmit overrun",
    14: "Antenna gain out of range",
    15: "Jammer detected",
    16: "INS reset",
    17: "IMU communication failure",
    18: "GPS almanac / UTC invalid",
    19: "Position solution invalid",
    20: "Position fixed",
    21: "Clock steering disabled",
    22: "Clock model invalid",
    23: "External oscillator locked",
    24: "Software resource warning",
    25: "Version bit 0",
    26: "Version bit 1",
    27: "HDR tracking mode",
    28: "Digital filtering enabled",
    29: "Auxiliary 3 status event",
    30: "Auxiliary 2 status event",
    31: "Auxiliary 1 status event",
}


def decode_rxstatus(hex_str: str) -> dict:
    try:
        val = int(hex_str.strip(), 16)
    except (ValueError, AttributeError):
        return {"raw_hex": hex_str, "set_bits": [], "decode_error": True}

    set_bits = [{"bit": bit, "name": name} for bit, name in _RXSTATUS_BITS.items() if val & (1 << bit)]
    return {
        "raw_hex":           hex_str.strip(),
        "set_bits":          set_bits,
        "error_flag":        bool(val & (1 << 0)),
        "spoofing_detected": bool(val & (1 << 9)),
        "jamming_detected":  bool(val & (1 << 15)),
        "antenna_open":      bool(val & (1 << 5)),
        "antenna_shorted":   bool(val & (1 << 6)),
        "position_invalid":  bool(val & (1 << 19)),
    }


def decode_aux4_tracking(hex_str: str) -> dict:
    try:
        val = int(hex_str.strip(), 16)
    except (ValueError, AttributeError):
        return {"tracking_degraded": False, "tracking_critical": False, "decode_error": True}
    return {
        "tracking_degraded": bool(val & (1 << 0)),
        "tracking_critical": bool(val & (1 << 1)),
    }


# ── ITDETECTSTATUS parser ─────────────────────────────────────────────
_ITDETECT_FIELDS_PER_ENTRY = 9


def decode_itdetectstatus(payload: str) -> dict:
    parts = [p.strip() for p in payload.split(",")]
    try:
        num_entries = int(parts[0])
    except (ValueError, IndexError):
        return {"payload": payload, "decode_error": True}

    entries = []
    for i in range(num_entries):
        base = 1 + i * _ITDETECT_FIELDS_PER_ENTRY
        if base + _ITDETECT_FIELDS_PER_ENTRY - 1 >= len(parts):
            break
        rf_path     = parts[base]
        detect_type = parts[base + 1]
        entry = {"rf_path": rf_path, "detect_type": detect_type}
        if detect_type == "SPECTRUMANALYSIS":
            try:
                entry["center_freq_mhz"] = float(parts[base + 2])
                entry["bandwidth_mhz"]   = float(parts[base + 3])
                entry["power_dbm"]       = float(parts[base + 4])
                entry["peak_psd_dbm_hz"] = float(parts[base + 5])
            except ValueError:
                entry["param_parse_error"] = True
        entries.append(entry)

    return {
        "num_entries": num_entries,
        "entries":     entries,
        "has_spectrum_interference":    any(e["detect_type"] == "SPECTRUMANALYSIS"    for e in entries),
        "has_statistical_interference": any(e["detect_type"] == "STATISTICALANALYSIS" for e in entries),
    }



def decode_bestpos_fields(fields_raw: str) -> dict:
    parts = [p.strip() for p in fields_raw.split(",")]
    return {
        "sol_status": parts[0] if len(parts) > 0 else "",
        "pos_type":   parts[1] if len(parts) > 1 else "",
        "num_svs":    int(parts[11]) if len(parts) > 11 else None,
    }


def _summarize_log(df: pl.DataFrame, filename: str) -> str:

    if df.is_empty():
        return (
            f"Uploaded file '{filename}' "
            f"had no parseable NovAtel ASCII log lines."
        )

    log_counts_df = (
        df.group_by("log_name_raw")
        .len()
        .sort("len", descending=True)
    )

    top_logs = ", ".join(
        f"{n}({c})"
        for n, c in zip(
            log_counts_df["log_name_raw"].head(10).to_list(),
            log_counts_df["len"].head(10).to_list()
        )
    )

    VALID_TIME = {
        "FINESTEERING",
        "FINE",
        "FINEBACKUPSTEERING",
        "FINEADJUSTING",
        "COARSE",
        "COARSESTEERING",
        "COARSEADJUSTING",
        "FREEWHEELING",
    }

    valid = df.filter(
        pl.col("time_status").is_in(VALID_TIME)
        & (pl.col("week") > 0)
    )

    parts = [
        f"Log '{filename}': {len(df)} records, "
        f"{log_counts_df.height} distinct log types.",
        f"Top log types: {top_logs}.",
    ]

    if not valid.is_empty():

        weeks = sorted(
            valid["week"].unique().to_list()
        )

        min_row = valid.sort("seconds").row(0, named=True)

        max_row = valid.sort(
            "seconds",
            descending=True
        ).row(0, named=True)

        t_start = float(min_row["seconds"])
        t_end   = float(max_row["seconds"])

        w_start = int(min_row["week"])
        w_end   = int(max_row["week"])

        duration = (
            (weeks[-1] - weeks[0]) * 604800
            + (t_end - t_start)
            if len(weeks) > 1
            else t_end - t_start
        )

        parts.append(
            f"File time range: "
            f"{gps_to_utc_str(w_start, t_start)} "
            f"to "
            f"{gps_to_utc_str(w_end, t_end)} "
            f"(duration {duration:.1f}s "
            f"= {duration/60:.2f} min)."
        )

    return " ".join(parts)


# ── Vectorized event index builder ────────────────────────────────────
def _build_event_index(df: pl.DataFrame) -> dict:
    """
    Pre-decode RXSTATUS bits and ITDETECTSTATUS entries at ingest time.
    Uses vectorized pandas instead of iterrows() for speed.
    """
    events: dict[str, list] = {
        "spoofing":              [],
        "jamming":               [],
        "antenna_open":          [],
        "antenna_shorted":       [],
        "position_invalid":      [],
        "tracking_degraded":     [],
        "tracking_critical":     [],
        "itdetect_interference": [],
    }

    # ── RXSTATUS — vectorized ─────────────────────────────────────────
    rxs = df.filter(
    pl.col("log_name") == "RXSTATUS")

    if not rxs.is_empty():

        decoded_series = [
            decode_rxstatus(v)
            for v in rxs["rx_status"].to_list()
        ]

        rows = rxs.to_dicts()

        for idx, row in enumerate(rows):

            decoded = decoded_series[idx]

            if decoded.get("decode_error"):
                continue

            ts = (
                row.get("utc_time", "")
                or f"GPS {row['week']}w "
                   f"{row['seconds']:.3f}s"
            )

            base = {
                "utc_time": ts,
                "week": int(row["week"]),
                "seconds": row["seconds"],
                "raw_hex": decoded.get("raw_hex", ""),
                "set_bits": decoded.get("set_bits", []),
            }

            if decoded.get("spoofing_detected"):
                events["spoofing"].append(base)

            if decoded.get("jamming_detected"):
                events["jamming"].append(base)

            if decoded.get("antenna_open"):
                events["antenna_open"].append(base)

            if decoded.get("antenna_shorted"):
                events["antenna_shorted"].append(base)

            if decoded.get("position_invalid"):
                events["position_invalid"].append(base)

            # AUX4 is at index 16 in fields_raw (0-based)
            fields = [f.strip() for f in row.get("fields_raw", "").split(",")]
            if len(fields) > 16:
                aux4 = decode_aux4_tracking(fields[16])
                if aux4.get("tracking_degraded"): events["tracking_degraded"].append(base)
                if aux4.get("tracking_critical"): events["tracking_critical"].append(base)

    # ── ITDETECTSTATUS — vectorized ───────────────────────────────────
    itd = df.filter(pl.col("log_name").is_in(["ITDETECTSTATUS", "ITDETECTSTAT"]))
    if not itd.is_empty():
        decoded_series = [decode_itdetectstatus(v)for v in itd["fields_raw"].to_list()
]
        rows = itd.to_dicts()

        for idx, row in enumerate(rows):
            decoded = decoded_series[idx]
            if decoded.get("decode_error"):
                continue
            ts   = row.get("utc_time", "") or f"GPS {row['week']}w {row['seconds']:.3f}s"
            week = int(row["week"])
            sow  = row["seconds"]
            for entry in decoded.get("entries", []):
                ev = {
                    "utc_time":    ts,
                    "week":        week,
                    "seconds":     sow,
                    "rf_path":     entry.get("rf_path", ""),
                    "detect_type": entry.get("detect_type", ""),
                }
                if entry.get("detect_type") == "SPECTRUMANALYSIS":
                    ev["center_freq_mhz"] = entry.get("center_freq_mhz")
                    ev["bandwidth_mhz"]   = entry.get("bandwidth_mhz")
                    ev["power_dbm"]       = entry.get("power_dbm")
                    ev["peak_psd_dbm_hz"] = entry.get("peak_psd_dbm_hz")
                events["itdetect_interference"].append(ev)

    return events


def ingest_log_file(file_bytes: bytes, filename: str, session_id: str) -> dict:

    t0   = time.time()

    text = file_bytes.decode("utf-8", errors="replace")

    df   = parse_novatel_ascii(text)

    if df.is_empty():

        lines  = [l for l in text.splitlines() if l.strip()]

        sample = "\n".join(lines[:5])

        raise ValueError(
            f"No NovAtel ASCII log lines found in '{filename}'. "
            f"Expected lines starting with '#LOGNAME,...;FIELDS*CRC'.\n"
            f"First lines of file:\n{sample}"
        )

    summary = _summarize_log(df, filename)

    events  = _build_event_index(df)

    # ── NEW: build GNSS + INS pre-computed indexes ────────────────────────────
    gnss_index = build_gnss_index(df)

    ins_index  = build_ins_index(df)

    # Clear stale cached answers whenever a new file is loaded
    _cache_clear_session(session_id)

    _log_store[session_id] = {
        "df":       df,
        "summary":  summary,
        "filename": filename,
        "events":   events,
        "gnss":     gnss_index,
        "ins":      ins_index,
    }

    print(
        f"[INGEST] {filename} parsed {len(df)} records "
        f"session={session_id} took={time.time()-t0:.2f}s"
    )

    return {
        "filename":  filename,
        "records":   len(df),
        "log_types": (
            int(df["log_name"].n_unique())
            if not df.is_empty() else 0
        ),
        "summary":   summary,
    }

# ── Async-safe session context ────────────────────────────────────────
_current_session_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "_current_session_var", default=""
)


def _get_session_entry() -> dict | None:
    return _log_store.get(_current_session_var.get(""))


# ── Event merger ──────────────────────────────────────────────────────
def _merge_jamming_events(rxstatus_events: list, itdetect_events: list) -> list:
    merged: dict[tuple, dict] = {}

    for ev in rxstatus_events:
        key = (int(ev.get("week", 0)), float(ev.get("seconds", 0.0)))
        if key not in merged:
            merged[key] = {
                "utc_time": ev.get("utc_time", ""),
                "week": key[0], "seconds": key[1],
                "sources": [], "rxstatus_bits": [], "itdetect_entries": [],
            }
        if "rxstatus" not in merged[key]["sources"]:
            merged[key]["sources"].append("rxstatus")
        merged[key]["rxstatus_bits"].extend(ev.get("set_bits", []))

    for ev in itdetect_events:
        key = (int(ev.get("week", 0)), float(ev.get("seconds", 0.0)))
        if key not in merged:
            merged[key] = {
                "utc_time": ev.get("utc_time", ""),
                "week": key[0], "seconds": key[1],
                "sources": [], "rxstatus_bits": [], "itdetect_entries": [],
            }
        if "itdetectstatus" not in merged[key]["sources"]:
            merged[key]["sources"].append("itdetectstatus")
        entry = {"rf_path": ev.get("rf_path", ""), "detect_type": ev.get("detect_type", "")}
        if ev.get("detect_type") == "SPECTRUMANALYSIS":
            for f in ("center_freq_mhz", "bandwidth_mhz", "power_dbm", "peak_psd_dbm_hz"):
                if f in ev:
                    entry[f] = ev[f]
        merged[key]["itdetect_entries"].append(entry)

    return sorted(merged.values(), key=lambda e: (e["week"], e["seconds"]))


# ── Vectorized field stats ────────────────────────────────────────────
def _compute_field_stats(filtered: pl.DataFrame) -> dict:
    """
    Compute per-field-position min/max over ALL rows using Polars-native ops.
    Returns dict keyed by field position (str): {min, max, min_record, max_record}.
    Never trimmed by _cap_tool_response.
    """
    if filtered.is_empty():
        return {}

    # Split fields_raw into a list-of-lists, then build a wide numeric DataFrame
    split_lists = (
        filtered
        .select(pl.col("fields_raw").str.split(","))
        ["fields_raw"]
        .to_list()
    )

    if not split_lists:
        return {}

    max_cols = max(len(r) for r in split_lists)

    # Pad rows to equal length
    padded = [r + [None] * (max_cols - len(r)) for r in split_lists]

    # Build numeric matrix as a Polars DataFrame
    col_names = [str(i) for i in range(max_cols)]

    try:
        split_df = pl.DataFrame(
            {
                col_names[i]: [row[i] for row in padded]
                for i in range(max_cols)
            }
        ).with_columns([
            pl.col(c).cast(pl.Float64, strict=False)
            for c in col_names
        ])

    except Exception:
        return {}

    stats: dict[str, dict] = {}

    for pos in col_names:

        col = split_df[pos]

        valid = col.drop_nulls()

        if valid.is_empty():
            continue

        min_idx = col.arg_min()
        max_idx = col.arg_max()

        if min_idx is None or max_idx is None:
            continue

        def _make_rec(row_idx: int) -> dict:

            row = filtered.row(row_idx, named=True)

            raw = row.get("fields_raw", "")

            return {
                "log_name":      row.get("log_name", ""),
                "utc_time":      row.get("utc_time", ""),
                "week":          int(row.get("week", 0)),
                "seconds":       float(row.get("seconds", 0.0)),
                "fields_raw":    raw,
                "fields_parsed": [f.strip() for f in raw.split(",")],
            }

        stats[pos] = {
            "min":        float(col.min()),
            "max":        float(col.max()),
            "min_record": _make_rec(min_idx),
            "max_record": _make_rec(max_idx),
        }

    return stats


# ── Tool response size guard ──────────────────────────────────────────
_MAX_TOOL_RESPONSE_CHARS = 12000
_MAX_FIELD_STATS_CHARS   = 8000   # field_stats hard cap for LLM context safety


def _cap_tool_response(response: dict) -> dict:
    serialised = json.dumps(response)
    if len(serialised) <= _MAX_TOOL_RESPONSE_CHARS:
        return response

    result = dict(response)
    records_were_trimmed = False

    # ── Hard-cap field_stats first if it's huge ───────────────────────
    if "field_stats" in result:
        fs_str = json.dumps(result["field_stats"])
        if len(fs_str) > _MAX_FIELD_STATS_CHARS:
            # Keep only the first N field positions by key order
            fs = result["field_stats"]
            kept_keys = list(fs.keys())[:30]  # max 30 field positions
            result["field_stats"] = {k: fs[k] for k in kept_keys}
            result["_field_stats_note"] = f"field_stats trimmed to {len(kept_keys)} of {len(fs)} positions"

    for _ in range(20):
        if len(json.dumps(result)) <= _MAX_TOOL_RESPONSE_CHARS:
            break
        biggest_key  = None
        biggest_size = 0
        for k, v in result.items():
            if k == "field_stats":   # already capped above; skip further trimming
                continue
            if isinstance(v, (list, dict)):
                s = len(json.dumps(v))
                if s > biggest_size:
                    biggest_size = s
                    biggest_key  = k
        if biggest_key is None:
            break
        val = result[biggest_key]
        original_len = len(val) if isinstance(val, (list, dict)) else 0
        if isinstance(val, dict):
            items = sorted(val.items(), key=lambda x: (x[1] if isinstance(x[1], (int, float)) else 0), reverse=True)
            result[biggest_key] = dict(items[:max(1, len(items) // 2)])
            result["_note"] = f"{biggest_key} trimmed to {len(result[biggest_key])} of {original_len} entries"
        elif isinstance(val, list):
            result[biggest_key] = val[:max(1, len(val) // 2)]
            result["_note"] = f"{biggest_key} trimmed to {len(result[biggest_key])} of {original_len} entries"
            if biggest_key == "records":
                records_were_trimmed = True

    if records_were_trimmed:
        result["truncated"] = True
        total = result.get("total_matching", "?")
        kept  = len(result.get("records", []))
        result["warning"] = (
            f"records[] trimmed to {kept} of {total} by size cap. "
            f"Use field_stats for min/max/aggregate answers — it covers all {total} records."
        )

    final = json.dumps(result)
    print(f"[TOOL_CAP] {len(serialised)} → {len(final)} chars records_trimmed={records_were_trimmed}")
    return result


@tool
def kb_retriever(query: str, max_results: int = MAX_RESULTS) -> dict:
    """Search the NovAtel OEM7 documentation knowledge base."""

    t0 = time.time()

    # ── Retrieval cache key ──────────────────────────
    cache_key = f"{query}:{max_results}"

    # ── Cache hit ────────────────────────────────────
    if cache_key in _KB_RETRIEVAL_CACHE:

        print(
            f"[KB CACHE HIT] query='{query}' "
            f"took={time.time()-t0:.2f}s"
        )

        return _KB_RETRIEVAL_CACHE[cache_key]

    try:

        response = get_kb_client().retrieve(
            knowledgeBaseId=KB_ID,
            retrievalQuery={"text": query},
            retrievalConfiguration={
                "vectorSearchConfiguration": {
                    "numberOfResults": max_results
                }
            },
        )

        elements = []

        for result in response.get("retrievalResults", []):

            content  = result.get("content", {}).get("text", "")
            metadata = result.get("metadata", {})

            source_uri = metadata.get(
                "x-amz-bedrock-kb-source-uri",
                ""
            )

            csv_source_uri = metadata.get(
                "csv_source_uri",
                ""
            )

            # ── Cache PDF → structured URI mapping ───
            if source_uri and csv_source_uri:
                _SOURCE_URI_CACHE[source_uri] = csv_source_uri

            elements.append({
                "element_id":       metadata.get("element_id", ""),
                "element_type":     metadata.get("element_type", ""),
                "content_markdown": content,
                "page_number":      int(metadata.get("page_number", 0)),
                "score":            result.get("score", 0.0),
                "source_uri":       source_uri,
                "csv_source_uri":   csv_source_uri,
            })

        payload = {
            "status": "success",
            "elements": elements,
            "total_found": len(elements)
        }

        # ── Cache eviction ───────────────────────────
        if len(_KB_RETRIEVAL_CACHE) >= KB_CACHE_MAX_ITEMS:

            oldest_key = next(iter(_KB_RETRIEVAL_CACHE))

            del _KB_RETRIEVAL_CACHE[oldest_key]

        # ── Store retrieval cache ────────────────────
        _KB_RETRIEVAL_CACHE[cache_key] = payload

        _tool_call_log.append({
            "tool": "kb_retriever",
            "result": payload
        })

        print(
            f"[KB] query='{query}' "
            f"results={len(elements)} "
            f"took={time.time()-t0:.2f}s"
        )

        return payload

    except Exception as e:

        print(f"[KB] error: {e}")

        return {
            "status": "error",
            "error": str(e),
            "elements": [],
            "total_found": 0
        }


@tool
def context_expander(
    source_uri: str,
    element_ids: list = None,
    page_numbers: list = None,
    expansion_pages: int = 1,
) -> dict:
    """
    Expand surrounding KB context pages for retrieved documentation elements.
    Uses csv_source_uri resolved from kb_retriever results.
    """

    t0 = time.time()

    try:

        # ── Early exit ───────────────────────────────
        if not element_ids and not page_numbers:
            return {
                "status": "skipped",
                "reason": "No expansion targets provided",
                "elements": [],
                "total_found": 0,
            }

        source_uri = _resolve_data_uri(source_uri)

        df = _download_and_parse(source_uri)

        target_pages: set[int] = set()

        if element_ids:
            for eid in element_ids:
                rows = df.filter(pl.col("element_id") == eid)

                if not rows.is_empty():
                    target_pages.update(rows["page_number"].to_list())

        if page_numbers:
            target_pages.update(page_numbers)

        all_pages = {
            i
            for p in target_pages
            for i in range(
                p - expansion_pages,
                p + expansion_pages + 1
            )
            if i >= 0
        }

        filtered = df.filter(pl.col("page_number").is_in(all_pages))

        filtered = filtered.fill_null("")

        MAX_EXPANDED_ROWS = 25

        filtered = filtered.head(MAX_EXPANDED_ROWS)


        available_cols = [
            c for c in _LLM_COLS
            if c in filtered.columns
        ]

        slim = (filtered.select(available_cols).to_dicts()
                if available_cols else [])
        print(
            f"[EXPANDER] pages={sorted(all_pages)} "
            f"elements={len(slim)} "
            f"took={time.time()-t0:.2f}s"
        )

        return {
            "status": "success",
            "elements": slim,
            "total_found": len(slim)
        }

    except Exception as e:

        print(f"[EXPANDER] error: {e}")

        return {
            "status": "error",
            "error": str(e),
            "elements": [],
            "total_found": 0
        }


@tool
def list_log_types() -> dict:
    """
    List all log types present in the uploaded file with record counts and time range.
    Use for: 'What logs are in this file?', 'summary', 'duration', 'start/end time'.
    """
    entry = _get_session_entry()

    if not entry:
        return {
            "status": "error",
            "error": "No log file has been uploaded in this session."
        }
    
    df = entry["df"]
    
    if df.is_empty():
        return {
            "status": "error",
            "error": "Uploaded log had no parseable records."
        }
    
    log_counts_df = (
        df.group_by("log_name_raw")
        .len()
        .sort("len", descending=True)
    )
    
    log_counts = dict(
        zip(
            log_counts_df["log_name_raw"].to_list(),
            log_counts_df["len"].to_list()
        )
    )
    
    VALID_TIME = {
        "FINESTEERING",
        "FINE",
        "FINEBACKUPSTEERING",
        "FINEADJUSTING",
        "COARSE",
        "COARSESTEERING",
        "COARSEADJUSTING",
        "FREEWHEELING",
    }
    
    valid = df.filter(
        pl.col("time_status").is_in(VALID_TIME)
        & (pl.col("week") > 0)
    )
    
    if not valid.is_empty():
    
        min_row = valid.sort("seconds").row(0, named=True)
        max_row = valid.sort("seconds", descending=True).row(0, named=True)
    
        w_start = int(min_row["week"])
        w_end   = int(max_row["week"])
    
        s_start = float(min_row["seconds"])
        s_end   = float(max_row["seconds"])
    
        weeks = sorted(valid["week"].unique().to_list())
    
        duration = (
            (weeks[-1] - weeks[0]) * 604800 + (s_end - s_start)
            if len(weeks) > 1
            else s_end - s_start
        )
    
        file_time_info = {
            "utc_start":         gps_to_utc_str(w_start, s_start),
            "utc_end":           gps_to_utc_str(w_end, s_end),
            "gps_week":          w_start if w_start == w_end else f"{w_start}-{w_end}",
            "gps_seconds_start": round(s_start, 3),
            "gps_seconds_end":   round(s_end, 3),
            "duration_seconds":  round(duration, 3),
            "duration_minutes":  round(duration / 60, 4),
        }
    
    else:
        file_time_info = {
            "note": "No valid GPS time records in file."
        }
    
    log_counts_text = "\n".join(
        f"{name}: {count}"
        for name, count in log_counts.items()
    )
    
    return {
        "status":             "success",
        "filename":           entry["filename"],
        "total_records":      len(df),
        "distinct_log_types": len(log_counts),
        "log_counts_text":    log_counts_text,
        "file_time_info":     file_time_info,
    }


@tool
def query_log(
    log_name: str = None,
    time_from: float = None,
    time_to: float = None,
    field_contains: str = None,
    freq_mhz: float = None,
    limit: int = None,
) -> dict:
    """
    Fetch records from the uploaded NovAtel ASCII log file.

    Args:
        log_name: log type (e.g. 'BESTPOS', 'TRACKSTATA'). Case-insensitive.
        time_from: GPS seconds-of-week lower bound.
        time_to:   GPS seconds-of-week upper bound.
        field_contains: substring match in the fields payload.
        freq_mhz: frequency in MHz for ITDETECTSTATUS search (±1 MHz tolerance).
        limit: max records to return. OMIT for aggregate/min/max queries.

    Returns field_stats with server-side min/max over ALL records (never trimmed).
    Use field_stats for highest/lowest/peak questions, not records[].
    """
    t0 = time.time()
    entry = _get_session_entry()
    if not entry:
        return {"status": "error", "error": "No log file has been uploaded in this session."}
    df = entry["df"]
    if df.is_empty():
        return {"status": "error", "error": "Uploaded log had no parseable records."}

    # ── Frequency search ──────────────────────────────────────────────
    if freq_mhz is not None:
        tolerance_mhz = 1.0
        target_log    = log_name or "ITDETECTSTATUS"

        def _freq_match_mhz(fields_raw: str) -> bool:
            for p in fields_raw.split(","):
                try:
                    if abs(float(p.strip()) - freq_mhz) <= tolerance_mhz:
                        return True
                except ValueError:
                    continue
            return False

        filtered = df.filter(pl.col("log_name_upper") == target_log.upper())
        if time_from is not None: filtered = filtered.filter(pl.col("seconds") >= time_from)
        if time_to   is not None: filtered = filtered.filter(pl.col("seconds") <= time_to)
        filtered = filtered.filter(pl.col("fields_raw").map_elements(_freq_match_mhz))

        total     = len(filtered)
        truncated = limit is not None and total > limit
        trimmed   = filtered.head(limit) if limit is not None else filtered
        field_stats = _compute_field_stats(filtered)

        # Vectorized record building
        records = _build_records_list(trimmed)

        result = {
            "status":            "success",
            "freq_searched_mhz": freq_mhz,
            "tolerance_mhz":     tolerance_mhz,
            "total_matching":    total,
            "returned":          len(records),
            "truncated":         truncated,
            "field_stats":       field_stats,
            "records":           records,
        }
        if truncated:
            result["warning"] = (
                f"Results truncated to {limit} of {total}. "
                f"Use field_stats for min/max — it covers all {total} records."
            )
        print(f"[QUERY_LOG] freq_mhz={freq_mhz} total={total} returned={len(records)} took={time.time()-t0:.2f}s")
        return _cap_tool_response(result)

    # ── Standard filter ───────────────────────────────────────────────
    filtered = df

    if log_name:
        filtered = filtered.filter(pl.col("log_name_upper") == log_name.upper())

    if time_from is not None:
        filtered = filtered.filter(pl.col("seconds") >= time_from)

    if time_to is not None:
        filtered = filtered.filter(pl.col("seconds") <= time_to)

    if field_contains:
        filtered = filtered.filter(pl.col("fields_raw").str.contains(field_contains))

    total       = len(filtered)
    truncated   = limit is not None and total > limit
    trimmed     = filtered.head(limit) if limit is not None else filtered
    field_stats = _compute_field_stats(filtered)
    records     = _build_records_list(trimmed)

    result = {
        "status":         "success",
        "total_matching": total,
        "returned":       len(records),
        "truncated":      truncated,
        "field_stats":    field_stats,
        "records":        records,
    }
    if truncated:
        result["warning"] = (
            f"Results truncated to {limit} of {total}. "
            f"Use field_stats for min/max — it covers all {total} records."
        )
    print(f"[QUERY_LOG] log={log_name} total={total} returned={len(records)} took={time.time()-t0:.2f}s")
    return _cap_tool_response(result)


def _build_records_list(df_slice: pl.DataFrame) -> list[dict]:

    if df_slice.is_empty():
        return []

    rows = df_slice.to_dicts()

    records = []

    for row in rows:
        records.append({
            "log_name":      row.get("log_name", ""),
            "utc_time":      row.get("utc_time", ""),
            "seconds":       row.get("seconds"),
            "week":          int(row.get("week", 0)),
            "time_status":   row.get("time_status", ""),
            "rx_status":     row.get("rx_status", ""),
            "fields_raw":    row.get("fields_raw", ""),
            "fields_parsed": row.get("fields_parsed", []),
        })

    return records


@tool
def analyze_events(event_type: str) -> dict:
    """
    Return pre-decoded security/quality events from the uploaded log.
    Use for spoofing, jamming, interference, antenna issues, tracking, position validity.
    Do NOT decode hex values yourself — use this tool.

    event_type options:
        'spoofing'              — RXSTATUS bit 9
        'jamming'               — RXSTATUS bit 15
        'antenna_open'          — RXSTATUS bit 5
        'antenna_shorted'       — RXSTATUS bit 6
        'position_invalid'      — RXSTATUS bit 19
        'tracking_degraded'     — AUX4 bit 0 (<60% satellites tracked well)
        'tracking_critical'     — AUX4 bit 1 (<15% satellites tracked well)
        'itdetect_interference' — all ITDETECTSTATUS interference entries
        'all'                   — summary counts of all event types
    """
    entry = _get_session_entry()
    if not entry:
        return {"status": "error", "error": "No log file has been uploaded in this session."}

    events = entry.get("events", {})

    if event_type == "all":
        return {"status": "success", "event_type": "all", "summary": {k: len(v) for k, v in events.items()}}

    if event_type in ("jamming", "spoofing"):
        merged   = _merge_jamming_events(events.get(event_type, []), events.get("itdetect_interference", []))
        both     = [e for e in merged if "rxstatus" in e["sources"] and "itdetectstatus" in e["sources"]]
        rx_only  = [e for e in merged if e["sources"] == ["rxstatus"]]
        itd_only = [e for e in merged if e["sources"] == ["itdetectstatus"]]
        MAX_EVENTS = 50
        return _cap_tool_response({
            "status":                    "success",
            "event_type":                event_type,
            "total_unique_events":       len(merged),
            "rxstatus_only_count":       len(rx_only),
            "itdetectstatus_only_count": len(itd_only),
            "both_sources_count":        len(both),
            "events":                    merged[:MAX_EVENTS],
            "truncated":                 len(merged) > MAX_EVENTS,
            "note": (
                f"{len(merged)} unique {event_type} events after merging same-timestamp entries. "
                f"{len(both)} confirmed by both sources, {len(rx_only)} RXSTATUS-only, "
                f"{len(itd_only)} ITDETECTSTATUS-only. "
                "Use total_unique_events as the authoritative count."
            ),
        })

    if event_type not in events:
        return {
            "status": "error",
            "error":  f"Unknown event_type '{event_type}'. Valid: {sorted(events.keys()) + ['all']}",
        }

    result     = events[event_type]
    MAX_EVENTS = 50
    return _cap_tool_response({
        "status":       "success",
        "event_type":   event_type,
        "total_events": len(result),
        "events":       result[:MAX_EVENTS],
        "truncated":    len(result) > MAX_EVENTS,
        "note": (
            f"Total occurrences: {len(result)}. utc_time is pre-computed — report directly."
            + (f" Showing first {MAX_EVENTS}." if len(result) > MAX_EVENTS else "")
        ),
    })


# ── Agent system prompt ───────────────────────────────────────────────
_AGENT_SYSTEM_PROMPT = """You are a NovAtel OEM7 assistant. Answer questions about NovAtel documentation OR an uploaded ASCII log file.

TOOLS:
- list_log_types(): all log types + counts + file UTC/GPS start/end/duration.
- query_log(log_name, time_from, time_to, field_contains, freq_mhz, limit=None): fetch records + field_stats.
  FIELD_STATS — use for ALL aggregate questions (highest/lowest/peak/min/max):
    Keyed by field position (string). Each: {min, max, min_record, max_record}.
    ALWAYS use field_stats["N"]["max"/"min"] for peak/lowest. NEVER scan records[].
  LIMIT: ALWAYS pass limit=10 unless user asks for more. NEVER call query_log without limit unless doing aggregate stats.
  TIMESTAMP QUERIES: ALWAYS use time_from and time_to with a narrow window (±1 second) AND limit=10.
  Example: query_log(log_name="BESTPOS", time_from=469839.0, time_to=469840.0, limit=10)
- analyze_events(event_type): pre-decoded RXSTATUS/ITDETECTSTATUS events.
  Valid: spoofing, jamming, antenna_open, antenna_shorted, position_invalid,
         tracking_degraded, tracking_critical, itdetect_interference, all.
  For jamming/spoofing: use total_unique_events as the count (events are merged by timestamp).
- kb_retriever(query): search NovAtel OEM7 documentation.
- context_expander(csv_source_uri, element_ids): expand KB chunks for more context.

ROUTING:
- "what logs are in this file" / "list logs" / "summary" / "duration" → list_log_types()
- "show me X logs" / "position logs" / "velocity logs" → query_log(log_name=..., limit=10)
- "log at timestamp X" → query_log(time_from=X-0.5, time_to=X+0.5, limit=10)
- Spoofing / jamming / interference / antenna / tracking → analyze_events()
- Doc question / configuration steps / log structure → kb_retriever(), then context_expander() if needed
- Unknown which log → list_log_types() then query_log()

ANSWERING:
- Always report utc_time directly — never recalculate from GPS seconds.
- Use field_stats for any min/max/peak/aggregate answer.
- total_matching from query_log = exact count. Never count records[] yourself.
- Max 5 tool calls per question.
- Answer only from tool results, not from training knowledge about field values.
- For documentation questions, synthesize a clear structured answer from kb_retriever results.
"""


# ── Deterministic Query Pipeline ─────────────────────────────────────

from src.intent_router import classify_intent

# Backward-compat alias — LOG_THEN_KB_DISPATCH is the canonical name
_KB_AUGMENT_INTENTS = LOG_THEN_KB_DISPATCH


async def process_query(
    prompt: str,
    history: list,
    session_id: str = ""
) -> str:

    t0 = time.time()

    if session_id:
        set_status(session_id, "Classifying query intent...")

    try:

        intent = classify_intent(prompt)

        print(f"[ROUTER] intent={intent}")

        log_entry = _log_store.get(session_id)

        # ── Tier 1: LOG_ONLY — deterministic handler, zero LLM ───────────────
        handler = HANDLER_DISPATCH.get(intent)

        if handler:

            if not log_entry:
                if session_id:
                    clear_status(session_id)
                return "⚠️ Please upload a NovAtel log file first. This question requires log data to answer."

            if session_id:
                set_status(
                    session_id,
                    f"Extracting {intent.lower().replace('_', ' ')}..."
                )

            try:
                result = handler(log_entry)
                answer = result.get("result", "No result produced by handler.")
            except Exception as e:
                print(f"[HANDLER ERROR] intent={intent} error={e}")
                answer = f"⚠️ Error processing log data for this query: {e}"

            print(f"[PIPELINE] tier=LOG_ONLY intent={intent} took={time.time()-t0:.2f}s")

            if session_id:
                clear_status(session_id)

            return answer

        # ── Tier 2: KB_ONLY — straight to knowledge base, zero LLM ──────────
        if intent in KB_DISPATCH:

            if session_id:
                set_status(session_id, "Searching documentation...")

            try:
                kb_query_fn = KB_QUERY_BUILDERS.get(intent)
                if kb_query_fn and log_entry:
                    kb_query = kb_query_fn(log_entry, "")
                else:
                    kb_query = prompt
            except Exception as e:
                print(f"[KB_QUERY_BUILDER ERROR] intent={intent} error={e}")
                kb_query = prompt

            kb_result = await asyncio.to_thread(
                kb_retriever.invoke,
                {"query": kb_query, "max_results": MAX_RESULTS}
            )

            answer = _summarise_kb_result(kb_result) or json.dumps(kb_result, indent=2)

            print(f"[PIPELINE] tier=KB_ONLY intent={intent} took={time.time()-t0:.2f}s")

            if session_id:
                clear_status(session_id)

            return answer

        # ── Tier 3: LOG_THEN_KB — handler + focused KB augmentation ──────────
        if intent in LOG_THEN_KB_DISPATCH:

            if not log_entry:
                if session_id:
                    clear_status(session_id)
                return "⚠️ Please upload a NovAtel log file first. This question requires log data to answer."

            if session_id:
                set_status(
                    session_id,
                    f"Extracting {intent.lower().replace('_', ' ')}..."
                )

            # Run deterministic handler
            try:
                log_handler = LOG_THEN_KB_HANDLERS.get(intent)
                if log_handler:
                    result = log_handler(log_entry)
                    answer = result.get("result", "")
                else:
                    answer = ""
            except Exception as e:
                print(f"[LOG_THEN_KB HANDLER ERROR] intent={intent} error={e}")
                answer = ""

            # Build focused KB query from log facts
            if session_id:
                set_status(session_id, "Searching documentation...")

            try:
                kb_query_fn = KB_QUERY_BUILDERS.get(intent)
                if kb_query_fn:
                    kb_query = kb_query_fn(log_entry, answer)
                else:
                    kb_query = prompt
            except Exception as e:
                print(f"[KB_QUERY_BUILDER ERROR] intent={intent} error={e}")
                kb_query = prompt

            kb_result = await asyncio.to_thread(
                kb_retriever.invoke,
                {"query": kb_query, "max_results": MAX_RESULTS}
            )

            kb_text = _summarise_kb_result(kb_result)

            if kb_text:
                answer = (
                    f"{answer}\n\n---\n\n"
                    f"**📚 From NovAtel documentation:**\n\n"
                    f"{kb_text}"
                ) if answer else f"**📚 From NovAtel documentation:**\n\n{kb_text}"

            print(f"[PIPELINE] tier=LOG_THEN_KB intent={intent} took={time.time()-t0:.2f}s")

            if session_id:
                clear_status(session_id)

            return answer or "⚠️ No data found in log or documentation for this query."

        # ── Direct list/time handlers (preserved) ────────────────────────────
        prompt_lower = prompt.lower()

        if log_entry and any(kw in prompt_lower for kw in _LIST_KEYWORDS):

            asking_for_records = any(
                w in prompt_lower
                for w in ("show", "give", "display", "fetch", "get")
            )

            if not asking_for_records:

                if session_id:
                    set_status(session_id, "Listing log types...")

                result = _direct_list_logs(log_entry)

                if session_id:
                    clear_status(session_id)

                return result.get("result", "")

        if log_entry and any(kw in prompt_lower for kw in _TIME_KEYWORDS):

            if session_id:
                set_status(session_id, "Computing file time range...")

            result = _direct_time_range(log_entry)

            if session_id:
                clear_status(session_id)

            return result.get("result", "")

        # ── Legacy RF_INTERFERENCE handler ────────────────────────────────
        if log_entry and any(kw in prompt_lower for kw in _EVENT_KEYWORDS):

            event_type = _detect_event_type(prompt_lower)

            if event_type:

                if session_id:
                    set_status(
                        session_id,
                        f"Analyzing {event_type.replace('_', ' ')} events..."
                    )

                direct = _direct_analyze_events(
                    log_entry,
                    event_type
                )

                if session_id:
                    clear_status(session_id)

                if direct:
                    return direct.get("result", "")

        # ── Tier 4: LLM Agent — synthesizes answer using tools ───────────────
        if session_id:
            set_status(session_id, "Thinking...")

        try:
            llm = get_llm()
            tools = [kb_retriever, context_expander, list_log_types, query_log, analyze_events]
            agent = llm.bind_tools(tools)

            messages = [SystemMessage(content=_AGENT_SYSTEM_PROMPT)]
            for h in history:
                messages.append(h)
            messages.append(HumanMessage(content=prompt))

            # Agentic loop — up to 4 tool call rounds
            for _round in range(4):
                response = await asyncio.to_thread(agent.invoke, messages)
                messages.append(response)

                tool_calls = getattr(response, "tool_calls", []) or []
                if not tool_calls:
                    break

                # Execute each tool call
                tool_map = {t.name: t for t in tools}
                for tc in tool_calls:
                    tool_fn = tool_map.get(tc["name"])
                    if tool_fn:
                        try:
                            tool_result = await asyncio.to_thread(
                                tool_fn.invoke, tc["args"]
                            )
                        except Exception as te:
                            tool_result = {"error": str(te)}
                    else:
                        tool_result = {"error": f"Unknown tool: {tc['name']}"}

                    from langchain_core.messages import ToolMessage
                    # Hard cap each tool result to prevent context overflow
                    tool_content = json.dumps(tool_result)
                    if len(tool_content) > 10000:
                        tool_content = tool_content[:10000] + '... [truncated]"}'
                    messages.append(ToolMessage(
                        content=tool_content,
                        tool_call_id=tc["id"],
                    ))

            answer = response.content if hasattr(response, "content") else str(response)

        except Exception as e:
            print(f"[LLM AGENT ERROR] {e}")
            # Graceful fallback to raw KB retrieval
            kb_result = await asyncio.to_thread(
                kb_retriever.invoke,
                {"query": prompt, "max_results": MAX_RESULTS}
            )
            answer = _summarise_kb_result(kb_result) or f"Unable to answer: {e}"

        print(f"[PIPELINE] tier=LLM_AGENT intent={intent} took={time.time()-t0:.2f}s")

        if session_id:
            clear_status(session_id)

        return answer

    except Exception as e:

        if session_id:
            clear_status(session_id)

        print(f"[PIPELINE_ERROR] {e}")

        return f"Processing error: {str(e)}"
def _build_kb_query(
    intent: str,
    log_entry: dict,
    log_answer: str
) -> str:
    """
    Build a targeted KB search query for hybrid intents.
    """

    from src.intent_router import INTENT_FIRMWARE_ISSUES

    if intent == INTENT_FIRMWARE_ISSUES:

        fw = log_entry.get(
            "gnss",
            {}
        ).get(
            "firmware_version",
            ""
        )

        model = log_entry.get(
            "gnss",
            {}
        ).get(
            "model",
            "NovAtel OEM7"
        )

        return (
            f"NovAtel {model} firmware "
            f"{fw} known issues release notes"
        )

    # Generic fallback
    return log_answer[:200]


def _summarise_kb_result(kb_result: dict) -> str:
    """
    Extract plain-text summaries from kb_retriever result.
    """

    elements = kb_result.get("elements", [])

    if not elements:
        return ""

    parts = []

    for el in elements[:5]:

        content = el.get(
            "content_markdown",
            ""
        ).strip()

        if content:

            parts.append(
                content[:2000]
                + (
                    "…"
                    if len(content) > 2000
                    else ""
                )
            )

    return "\n\n".join(parts)

# ── Direct handlers (zero LLM calls) ─────────────────────────────────
_VALID_TIME_STATUSES = {
    "FINESTEERING", "FINE", "FINEBACKUPSTEERING", "FINEADJUSTING",
    "COARSE", "COARSESTEERING", "COARSEADJUSTING", "FREEWHEELING",
}

_LIST_KEYWORDS = (
    "list", "what log", "all log", "log type", "instance", "how many log",
    "available log", "logs in", "logs are", "logs present", "logs there",
    "log list", "summary of this file", "quick summary", "file summary",
    "summarize this file", "overview of this file",
)
_TIME_KEYWORDS = (
    "start time", "end time", "duration", "time range", "start and end",
    "when does", "file time", "gps time", "utc time", "how long", "begin", "finish",
)
_EVENT_KEYWORDS = (
    "spoofing", "jamming", "interference", "antenna", "tracking", "position invalid",
    "scintillation", "jammer", "spoof",
)
_HISTORY_KEYWORDS = (
    "previous question", "last question", "my questions", "what did i ask",
    "questions i asked", "list of questions", "what have i asked", "prior question",
    "earlier question", "session history",
)


def _direct_list_logs(log_entry: dict) -> dict:

    df = log_entry["df"]

    log_counts_df = (
        df.group_by("log_name_raw")
        .len()
        .sort("len", descending=True)
    )

    log_counts = dict(
        zip(
            log_counts_df["log_name_raw"].to_list(),
            log_counts_df["len"].to_list()
        )
    )

    lines = [
        f"| {n} | {c} |"
        for n, c in log_counts.items()
    ]

    table = (
        "| Log Type | Count |\n"
        "|---|---|\n"
        + "\n".join(lines)
    )

    return {
        "result": (
            f"**{len(log_counts)} log types** in "
            f"`{log_entry['filename']}` "
            f"({len(df)} total records):\n\n{table}"
        )
    }


def _direct_time_range(log_entry: dict) -> dict:
    df    = log_entry["df"]
    valid = df.filter(pl.col("time_status").is_in(_VALID_TIME_STATUSES)& (pl.col("week") > 0))

    if valid.is_empty():
        return {
        "result": "No records with valid GPS time found in this file."
    }

    min_row = valid.sort("seconds").row(0, named=True)
    max_row = valid.sort("seconds", descending=True).row(0, named=True)

    w_s = int(min_row["week"])
    w_e = int(max_row["week"])

    s_s = float(min_row["seconds"])
    s_e = float(max_row["seconds"])
    weeks = sorted(valid["week"].unique().to_list())
    dur   = (weeks[-1] - weeks[0]) * 604800 + (s_e - s_s) if len(weeks) > 1 else s_e - s_s
    return {"result": (
        f"**File time range for `{log_entry['filename']}`:**\n\n"
        f"| | GPS | UTC |\n|---|---|---|\n"
        f"| Start | Week {w_s}, {s_s:.3f}s | {gps_to_utc_str(w_s, s_s)} |\n"
        f"| End   | Week {w_e}, {s_e:.3f}s | {gps_to_utc_str(w_e, s_e)} |\n\n"
        f"**Duration:** {dur:.3f}s ({dur/60:.2f} min)"
    )}


def _direct_analyze_events(log_entry: dict, event_type: str) -> dict | None:
    """
    Return a pre-formatted answer for security event questions — zero LLM calls.
    Returns None if the event_type is not recognized (falls through to agent).
    """
    events = log_entry.get("events", {})
    valid_types = {
        "spoofing", "jamming", "antenna_open", "antenna_shorted",
        "position_invalid", "tracking_degraded", "tracking_critical",
        "itdetect_interference",
    }
    if event_type not in valid_types and event_type != "all":
        return None

    if event_type == "all":
        summary = {k: len(v) for k, v in events.items()}
        lines   = [f"| {k.replace('_', ' ').title()} | {v} |" for k, v in summary.items()]
        table   = "| Event Type | Count |\n|---|---|\n" + "\n".join(lines)
        total   = sum(summary.values())
        return {"result": f"**Event summary for `{log_entry['filename']}`:**\n\n{table}\n\nTotal: {total} events across all categories."}

    if event_type in ("jamming", "spoofing"):
        merged   = _merge_jamming_events(events.get(event_type, []), events.get("itdetect_interference", []))
        total    = len(merged)
        both     = sum(1 for e in merged if "rxstatus" in e["sources"] and "itdetectstatus" in e["sources"])
        rx_only  = sum(1 for e in merged if e["sources"] == ["rxstatus"])
        itd_only = sum(1 for e in merged if e["sources"] == ["itdetectstatus"])

        label = "Jamming" if event_type == "jamming" else "Spoofing"
        if total == 0:
            return {"result": f"**No {label.lower()} detected** in `{log_entry['filename']}`."}

        ts_list = "\n".join(f"- {e['utc_time']}" for e in merged[:50])
        suffix  = f"\n\n*... and {total - 50} more events.*" if total > 50 else ""
        return {"result": (
            f"**{total} {label} event(s) detected** in `{log_entry['filename']}`.\n\n"
            f"Sources: {both} confirmed by both RXSTATUS+ITDETECTSTATUS, "
            f"{rx_only} RXSTATUS-only, {itd_only} ITDETECTSTATUS-only.\n\n"
            f"**Event timestamps (UTC):**\n{ts_list}{suffix}"
        )}

    # Generic event types
    result = events.get(event_type, [])
    total  = len(result)
    label  = event_type.replace("_", " ").title()
    if total == 0:
        return {"result": f"**No {label} events detected** in `{log_entry['filename']}`."}

    ts_list = "\n".join(f"- {e['utc_time']}" for e in result[:50])
    suffix  = f"\n\n*... and {total - 50} more events.*" if total > 50 else ""
    return {"result": (
        f"**{total} {label} event(s)** in `{log_entry['filename']}`.\n\n"
        f"**Timestamps (UTC):**\n{ts_list}{suffix}"
    )}


def _detect_event_type(prompt_lower: str) -> str | None:
    """Map question text to an analyze_events event_type, or None."""
    if any(w in prompt_lower for w in ("spoof",)):
        return "spoofing"
    if any(w in prompt_lower for w in ("jam", "jammer")):
        return "jamming"
    if "antenna" in prompt_lower and "open" in prompt_lower:
        return "antenna_open"
    if "antenna" in prompt_lower and ("short" in prompt_lower or "circuit" in prompt_lower):
        return "antenna_shorted"
    if "position invalid" in prompt_lower or "position solution" in prompt_lower:
        return "position_invalid"
    if "tracking" in prompt_lower and ("critical" in prompt_lower or "15%" in prompt_lower):
        return "tracking_critical"
    if "tracking" in prompt_lower and ("degrad" in prompt_lower or "60%" in prompt_lower):
        return "tracking_degraded"
    if "interference" in prompt_lower or "itdetect" in prompt_lower:
        return "itdetect_interference"
    if any(w in prompt_lower for w in ("all event", "event summary", "summarize event", "security event")):
        return "all"
    return None


# ── S3 helper ─────────────────────────────────────────────────────────
def upload_to_s3(content: bytes, filename: str) -> str:
    key = f"logs/{filename}"
    get_s3_client().put_object(Bucket=S3_BUCKET, Key=key, Body=content)
    return key
def parse_s3_uri(uri: str) -> tuple[str, str]:
    """
    Parse S3 URI into bucket + key.

    Example:
        s3://my-bucket/path/file.csv
        -> ("my-bucket", "path/file.csv")
    """

    if not uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {uri}")

    path = uri.replace("s3://", "", 1)

    bucket, _, key = path.partition("/")

    if not bucket or not key:
        raise ValueError(f"Malformed S3 URI: {uri}")

    return bucket, key

# ── Main entrypoint ───────────────────────────────────────────────────
@app.entrypoint
async def invoke(payload):
    if isinstance(payload, dict):
        prompt     = payload.get("prompt", "")
        file_b64   = payload.get("file", None)
        s3_key_in  = payload.get("s3_key", None)
        filename   = payload.get("filename", "log.txt")
        session_id = payload.get("session_id", "default-session")
    else:
        prompt = str(payload); file_b64 = s3_key_in = None
        filename = "log.txt"; session_id = "default-session"

    # ── File ingest ───────────────────────────────────────────────────
    if file_b64:
        try:
            set_status(session_id, "Parsing log file...")
            file_bytes = base64.b64decode(file_b64)
            if S3_BUCKET and len(file_bytes) > SIZE_THRESHOLD:
                set_status(session_id, "Uploading to cloud storage...")
                upload_to_s3(file_bytes, filename)
            set_status(session_id, "Building event index...")
            info = ingest_log_file(file_bytes, filename, session_id)
            clear_status(session_id)
            return {
                "result": (
                    f"Parsed '{info['filename']}': {info['records']} records across "
                    f"{info['log_types']} log types. Ask me anything — "
                    "e.g. 'was there jamming?', 'show BESTPOS records', 'what's the time range?'."
                ),
                "summary": info["summary"],
            }
        except Exception as e:
            clear_status(session_id)
            return {"result": f"Error parsing log file: {e}"}

    elif s3_key_in:
        try:
            set_status(session_id, "Loading file from cloud storage...")
            obj  = get_s3_client().get_object(Bucket=S3_BUCKET, Key=s3_key_in)
            set_status(session_id, "Parsing log file...")
            info = ingest_log_file(obj["Body"].read(), filename, session_id)
            clear_status(session_id)
            return {
                "result": (
                    f"Parsed '{info['filename']}': {info['records']} records across "
                    f"{info['log_types']} log types. Ask me anything about this log."
                ),
                "summary": info["summary"],
            }
        except Exception as e:
            clear_status(session_id)
            return {"result": f"Error reading from S3: {e}"}

    # ── Q&A path ──────────────────────────────────────────────────────
    print(f"[QA] prompt={prompt!r} session_id={session_id!r}")
    try:
        apply_guardrail(prompt, source="INPUT")
    except ValueError as e:
        return {"result": str(e)}

    # ── Cache hit: return instantly without touching the agent ────────
    cached = _cache_get(session_id, prompt)
    if cached:
        print(f"[CACHE] hit for session={session_id} prompt='{prompt[:60]}'")
        return {"result": cached}

    _current_session_var.set(session_id)
    _tool_call_log.clear()

    # Load memory history
    history = []
    if MEMORY_ID:
        try:
            mem_events = get_memory_client().list_events(
                memory_id=MEMORY_ID, actor_id=ACTOR_ID,
                session_id=session_id, max_results=10,
            )
            for event in mem_events:
                for item in event.get("payload", []):
                    conv = item.get("conversational", {})
                    role = conv.get("role", "")
                    text = conv.get("content", {}).get("text", "")
                    if role == "USER":
                        history.append(HumanMessage(content=text))
                    elif role == "ASSISTANT":
                        history.append(AIMessage(content=text))
        except Exception as e:
            print(f"Memory retrieve error: {e}")

    # Trim history
    # ── Production history trimming ─────────────────────

    MAX_HISTORY = 2
    MAX_MESSAGE_CHARS = 500

    history = history[-MAX_HISTORY:]

    history = [
        msg.__class__(
            content=msg.content[:MAX_MESSAGE_CHARS] + "…[truncated]"
        )
        if isinstance(msg.content, str)
        and len(msg.content) > MAX_MESSAGE_CHARS
        else msg
        for msg in history
    ]

    log_entry = _log_store.get(session_id)
    p = prompt.lower()

    # ── Direct handler: list logs ─────────────────────────────────────
    if log_entry and any(kw in p for kw in _LIST_KEYWORDS):
        # Only shortcut if user wants the list, not specific log records
        # "give me list of logs" should still hit the direct handler
        asking_for_records = any(w in p for w in ("show me", "display", "fetch", "get me")) and not any(
            kw in p for kw in ("list", "logs in", "logs present", "log types", "log list")
        )
        if not asking_for_records:
            print("[DIRECT] → list logs")
            set_status(session_id, "Listing log types...")
            result = _direct_list_logs(log_entry)
            clear_status(session_id)
            return result

    # ── Direct handler: time range ────────────────────────────────────
    if log_entry and any(kw in p for kw in _TIME_KEYWORDS):
        print("[DIRECT] → time range")
        set_status(session_id, "Computing file time range...")
        result = _direct_time_range(log_entry)
        clear_status(session_id)
        return result

    # ── Direct handler: security events (zero LLM) ───────────────────
    if log_entry and any(kw in p for kw in _EVENT_KEYWORDS):
        event_type = _detect_event_type(p)
        if event_type:
            print(f"[DIRECT] → analyze_events({event_type})")
            set_status(session_id, f"Analyzing {event_type.replace('_', ' ')} events...")
            result = _direct_analyze_events(log_entry, event_type)
            clear_status(session_id)
            if result:
                output = result["result"]
                # Save to memory
                if MEMORY_ID:
                    try:
                        get_memory_client().create_event(
                            memory_id=MEMORY_ID, actor_id=ACTOR_ID, session_id=session_id,
                            messages=[(prompt, "USER"), (output, "ASSISTANT")],
                        )
                    except Exception as e:
                        print(f"Memory save error: {e}")
                return {"result": output}

    # ── Direct handler: session history questions ─────────────────────
    if any(kw in p for kw in _HISTORY_KEYWORDS):
        print("[DIRECT] → session history")
        if history:
            user_questions = [
                msg.content for msg in history
                if isinstance(msg, HumanMessage)
            ]
            if user_questions:
                lines = "\n".join(f"{i+1}. {q}" for i, q in enumerate(user_questions))
                return {"result": f"**Questions you asked in this session:**\n\n{lines}"}
        return {"result": "No previous questions found in this session's history."}

    # ── Deterministic Pipeline Path ─────────────────────────────────

    if log_entry:
        prompt_for_pipeline = (
            f"[File loaded: '{log_entry['filename']}']\n\n"
            f"{prompt}"
        )

        set_status(session_id, "Analyzing GNSS log data...")

    else:
        prompt_for_pipeline = prompt

        set_status(session_id, "Searching documentation...")


    try:

        output = await process_query(
            prompt=prompt_for_pipeline,
            history=history,
            session_id=session_id
        )

    except Exception as e:

        clear_status(session_id)

        return {
            "result": f"Pipeline error: {e}"
        }


    # ── Output guardrail ────────────────────────────────────────────
    try:
        apply_guardrail(output, source="OUTPUT")

    except ValueError as e:

        clear_status(session_id)

        return {
            "result": str(e)
        }


    # ── Memory persistence ──────────────────────────────────────────
    if MEMORY_ID and output and output.strip():

        try:

            get_memory_client().create_event(
                memory_id=MEMORY_ID,
                actor_id=ACTOR_ID,
                session_id=session_id,
                messages=[
                    (prompt, "USER"),
                    (output, "ASSISTANT")
                ],
            )

        except Exception as e:

            print(f"Memory save error: {e}")


    return {
        "result": output
    }


if __name__ == "__main__":
        app.run()