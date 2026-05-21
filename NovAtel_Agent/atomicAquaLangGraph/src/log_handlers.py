"""
log_handlers.py — Deterministic (zero-LLM) handlers for all 56 diagnostic questions.

Each handler receives a log_entry dict:
    {
        "df":       polars.DataFrame,
        "summary":  str,
        "filename": str,
        "events":   dict,          # pre-built by _build_event_index
        "gnss":     dict,          # pre-built by build_gnss_index
        "ins":      dict,          # pre-built by build_ins_index
    }

All handlers return {"result": "<markdown string>"}.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from typing import Any

import polars as pl

# ── Helpers ───────────────────────────────────────────────────────────────────

def _fmt(v: Any, decimals: int = 3) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, float):
        return f"{v:.{decimals}f}"
    return str(v)


def _no_file() -> dict:
    return {"result": "⚠️ No log file has been uploaded in this session."}


def _no_data(label: str) -> dict:
    return {"result": f"⚠️ No **{label}** records found in this file."}


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    sep = "|".join("---" for _ in headers)
    header_row = "| " + " | ".join(headers) + " |"
    sep_row = f"|{sep}|"
    data_rows = "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in rows)
    return f"{header_row}\n{sep_row}\n{data_rows}"


def _first_fields(fields_raw: str, n: int) -> list[str]:
    return [p.strip() for p in fields_raw.split(",")][:n]


# ── Index builders (called once at ingest) ────────────────────────────────────

def build_gnss_index(df: pl.DataFrame) -> dict:
    """
    Pre-compute all GNSS facts needed for deterministic answers.
    Returns a dict stored in log_entry["gnss"].
    """
    g: dict = {}

    # ── VERSION ──────────────────────────────────────────────────────────────
    ver = df.filter(pl.col("log_name_upper") == "VERSION")
    if not ver.is_empty():
        raw = ver.row(0, named=True).get("fields_raw", "")
        parts = [p.strip() for p in raw.split(",")]
        # VERSION fields: num_components, type, model, psn, hwver, swver, ...
        g["firmware_version"] = parts[5] if len(parts) > 5 else parts[-1] if parts else "Unknown"
        g["model"]            = parts[2] if len(parts) > 2 else "Unknown"
        g["hw_version"]       = parts[4] if len(parts) > 4 else "Unknown"
        g["version_raw"]      = raw
    else:
        g["firmware_version"] = None
        g["model"]            = None
        g["hw_version"]       = None

    # ── RXSTATUS events (resets / power) ─────────────────────────────────────
    rxs = df.filter(pl.col("log_name_upper") == "RXSTATUS")
    g["rxstatus_count"] = len(rxs)

    # ── BESTPOS ───────────────────────────────────────────────────────────────
    bp = df.filter(pl.col("log_name_upper").is_in(["BESTPOS", "BESTPOSA"]))
    if not bp.is_empty():
        rows = bp.to_dicts()
        sol_statuses, pos_types, num_svs_list, stdev_lat_list = [], [], [], []
        for r in rows:
            parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
            if len(parts) > 11:
                sol_statuses.append(parts[0])
                pos_types.append(parts[1])
                try:
                    num_svs_list.append(int(parts[11]))
                except ValueError:
                    pass
            if len(parts) > 7:
                try:
                    stdev_lat_list.append(float(parts[7]))  # lat stdev (m)
                except ValueError:
                    pass

        g["bestpos_count"]      = len(rows)
        g["sol_status_counts"]  = dict(Counter(sol_statuses))
        g["pos_type_counts"]    = dict(Counter(pos_types))
        g["pos_types_seen"]     = sorted(set(pos_types))
        g["num_svs_min"]        = min(num_svs_list) if num_svs_list else None
        g["num_svs_max"]        = max(num_svs_list) if num_svs_list else None
        g["num_svs_mean"]       = round(statistics.mean(num_svs_list), 1) if num_svs_list else None
        g["stdev_lat_min"]      = min(stdev_lat_list) if stdev_lat_list else None
        g["stdev_lat_max"]      = max(stdev_lat_list) if stdev_lat_list else None
        g["stdev_lat_mean"]     = round(statistics.mean(stdev_lat_list), 4) if stdev_lat_list else None

        # First valid fix time
        for r in rows:
            parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
            if parts and parts[0] == "SOL_COMPUTED":
                g["first_fix_utc"]  = r.get("utc_time", "")
                g["first_fix_week"] = int(r.get("week", 0))
                g["first_fix_sow"]  = float(r.get("seconds", 0))
                break

        # Position type timeline (detect changes)
        pos_type_changes = []
        prev = None
        for r in rows:
            parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
            pt = parts[1] if len(parts) > 1 else ""
            if pt != prev:
                pos_type_changes.append({"utc_time": r.get("utc_time", ""), "pos_type": pt})
                prev = pt
        g["pos_type_changes"] = pos_type_changes

        # Periods of invalid solution
        invalid_periods = []
        in_invalid = False
        invalid_start = None
        for r in rows:
            parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
            is_invalid = parts[0] != "SOL_COMPUTED" if parts else True
            if is_invalid and not in_invalid:
                in_invalid = True
                invalid_start = r.get("utc_time", "")
            elif not is_invalid and in_invalid:
                in_invalid = False
                invalid_periods.append({"start": invalid_start, "end": r.get("utc_time", "")})
        g["invalid_periods"] = invalid_periods

    else:
        g["bestpos_count"]   = 0
        g["pos_types_seen"]  = []
        g["pos_type_changes"]= []
        g["invalid_periods"] = []

    # ── TRACKSTAT ─────────────────────────────────────────────────────────────
    ts_df = df.filter(pl.col("log_name_upper") == "TRACKSTAT")
    if not ts_df.is_empty():
        cno_all = []
        dropouts = 0
        constellations_seen: set[str] = set()
        for r in ts_df.to_dicts():
            parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
            # TRACKSTAT: sol_stat, pos_type, cutoff, num_svs,
            # then per-sv: prn, glofreq, ch_tr_status, psr_res, doppler_res, cno, ...
            try:
                num_ch = int(parts[3]) if len(parts) > 3 else 0
            except ValueError:
                num_ch = 0
            for i in range(num_ch):
                base = 4 + i * 10
                if base + 8 >= len(parts):
                    break
                prn_str = parts[base]
                # Constellation from PRN: G=GPS, R=GLO, E=GAL, C=BDS
                if prn_str and prn_str[0].isalpha():
                    constellations_seen.add(prn_str[0])
                try:
                    cno = float(parts[base + 8])
                    cno_all.append(cno)
                    if cno < 10:
                        dropouts += 1
                except (ValueError, IndexError):
                    pass

        g["cno_min"]            = min(cno_all) if cno_all else None
        g["cno_max"]            = max(cno_all) if cno_all else None
        g["cno_mean"]           = round(statistics.mean(cno_all), 1) if cno_all else None
        g["cno_stdev"]          = round(statistics.stdev(cno_all), 2) if len(cno_all) > 1 else 0.0
        g["low_cno_events"]     = dropouts
        g["constellations_seen"]= sorted(constellations_seen)
    else:
        g["cno_min"] = g["cno_max"] = g["cno_mean"] = g["cno_stdev"] = None
        g["low_cno_events"]      = 0
        g["constellations_seen"] = []

    # ── PSRDOP / PSRDOP2 ─────────────────────────────────────────────────────
    dop_df = df.filter(pl.col("log_name_upper").is_in(["PSRDOP", "PSRDOP2"]))
    if not dop_df.is_empty():
        hdops, vdops, pdops = [], [], []
        for r in dop_df.to_dicts():
            parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
            # PSRDOP: gdop, pdop, hdop, vdop, tdop, cutoff
            try:
                pdops.append(float(parts[1]))
                hdops.append(float(parts[2]))
                vdops.append(float(parts[3]))
            except (ValueError, IndexError):
                pass
        g["pdop_min"]  = min(pdops)  if pdops else None
        g["pdop_max"]  = max(pdops)  if pdops else None
        g["pdop_mean"] = round(statistics.mean(pdops), 2) if pdops else None
        g["hdop_min"]  = min(hdops)  if hdops else None
        g["hdop_max"]  = max(hdops)  if hdops else None
        g["vdop_min"]  = min(vdops)  if vdops else None
        g["vdop_max"]  = max(vdops)  if vdops else None
        # High DOP periods (PDOP > 4)
        high_dop_times = []
        for r in dop_df.to_dicts():
            parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
            try:
                if float(parts[1]) > 4.0:
                    high_dop_times.append(r.get("utc_time", ""))
            except (ValueError, IndexError):
                pass
        g["high_dop_periods"] = high_dop_times
    else:
        g["pdop_min"] = g["pdop_max"] = g["pdop_mean"] = None
        g["hdop_min"] = g["hdop_max"] = g["vdop_min"] = g["vdop_max"] = None
        g["high_dop_periods"] = []

    # ── RANGECMP / RANGE — measurement health & parity errors ────────────────
    rng_df = df.filter(pl.col("log_name_upper").is_in(["RANGE", "RANGECMP"]))
    g["range_records"] = len(rng_df)

    # ── BESTVEL ───────────────────────────────────────────────────────────────
    bv = df.filter(pl.col("log_name_upper") == "BESTVEL")
    if not bv.is_empty():
        speeds = []
        for r in bv.to_dicts():
            parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
            try:
                speeds.append(float(parts[4]))  # horizontal speed m/s
            except (ValueError, IndexError):
                pass
        g["speed_min"]  = min(speeds) if speeds else None
        g["speed_max"]  = max(speeds) if speeds else None
        g["speed_mean"] = round(statistics.mean(speeds), 2) if speeds else None
    else:
        g["speed_min"] = g["speed_max"] = g["speed_mean"] = None

    # ── GLOALMANAC / GALCLOCK etc. — constellation indicators ────────────────
    for const_log, const_name in [("GLOALMANAC", "GLONASS"), ("GALCLOCK", "Galileo"),
                                   ("BDSALMANAC", "BeiDou")]:
        if not df.filter(pl.col("log_name_upper") == const_log).is_empty():
            g["constellations_seen"] = list(set(g.get("constellations_seen", []) + [const_name[0]]))

    # ── CORRECTION logs ───────────────────────────────────────────────────────
    for corr_log in ["SBASINFO", "RTCMRECV", "DIFFSTAT", "RTKSTATUS", "RTKVEL"]:
        key = corr_log.lower() + "_count"
        g[key] = len(df.filter(pl.col("log_name_upper") == corr_log))

    # ── RXSTATUSEVENT — resets / interruptions ────────────────────────────────
    rxevt = df.filter(pl.col("log_name_upper") == "RXSTATUSEVENT")
    reset_events = []
    if not rxevt.is_empty():
        for r in rxevt.to_dicts():
            fields = r.get("fields_raw", "").upper()
            if any(w in fields for w in ["RESET", "COLD", "WARM", "POWER"]):
                reset_events.append(r.get("utc_time", ""))
    g["reset_events"] = reset_events

    # ── ANTENNA CONFIG (ANTENNAINFO / SETANTENNA) ─────────────────────────────
    ant_df = df.filter(pl.col("log_name_upper") == "ANTENNAINFO")
    if ant_df.is_empty():
        ant_df = df.filter(pl.col("log_name_upper") == "SETANTENNA")
    if not ant_df.is_empty():
        ant_parts = [p.strip() for p in ant_df.row(0, named=True).get("fields_raw", "").split(",")]
        g["antenna_model"]    = ant_parts[0] if len(ant_parts) > 0 else None
        try:
            g["antenna_offset_h"] = float(ant_parts[1]) if len(ant_parts) > 1 else None
        except (ValueError, TypeError):
            g["antenna_offset_h"] = None
        try:
            g["antenna_offset_e"] = float(ant_parts[2]) if len(ant_parts) > 2 else None
        except (ValueError, TypeError):
            g["antenna_offset_e"] = None
        try:
            g["antenna_offset_n"] = float(ant_parts[3]) if len(ant_parts) > 3 else None
        except (ValueError, TypeError):
            g["antenna_offset_n"] = None
    else:
        g["antenna_model"]    = None
        g["antenna_offset_h"] = None
        g["antenna_offset_e"] = None
        g["antenna_offset_n"] = None

    # ── DIFFSTAT stats ────────────────────────────────────────────────────────
    diff_df = df.filter(pl.col("log_name_upper") == "DIFFSTAT")
    if not diff_df.is_empty():
        diff_applied_count   = 0
        diff_rejected_count  = 0
        diff_rejection_reasons: set[str] = set()
        correction_latency_values: list[float] = []
        for r in diff_df.to_dicts():
            parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
            # DIFFSTAT fields: sol_status, pos_type, diff_age, diff_ratio, ...
            sol_status = parts[0] if parts else ""
            if sol_status == "SOL_COMPUTED":
                diff_applied_count += 1
            else:
                diff_rejected_count += 1
                if sol_status:
                    diff_rejection_reasons.add(sol_status)
            try:
                correction_latency_values.append(float(parts[2]))
            except (ValueError, IndexError):
                pass
        g["diff_applied_count"]        = diff_applied_count
        g["diff_rejected_count"]       = diff_rejected_count
        g["diff_rejection_reasons"]    = sorted(diff_rejection_reasons)
        g["correction_latency_values"] = correction_latency_values
    else:
        g["diff_applied_count"]        = 0
        g["diff_rejected_count"]       = 0
        g["diff_rejection_reasons"]    = []
        g["correction_latency_values"] = []

    # ── RANGE / RANGECMP parity errors ────────────────────────────────────────
    # rng_df was already filtered above; reuse g["range_records"] count
    rng_parity_df = df.filter(pl.col("log_name_upper").is_in(["RANGE", "RANGECMP"]))
    if not rng_parity_df.is_empty():
        parity_error_count = 0
        parity_error_prns: set[str] = set()
        for r in rng_parity_df.to_dicts():
            parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
            # Field index 0 is obs_count (number of channel entries)
            try:
                obs_count = int(parts[0])
            except (ValueError, IndexError):
                obs_count = 0
            # Each channel entry: prn, glofreq, ch_tr_status_hex, psr, psr_std,
            #                     adr, adr_std, dopp, cn0, locktime, psr_res  (11 fields)
            _RANGE_FIELDS_PER_CHANNEL = 11
            for i in range(obs_count):
                base = 1 + i * _RANGE_FIELDS_PER_CHANNEL
                if base + 2 >= len(parts):
                    break
                prn_str        = parts[base]
                ch_tr_status_s = parts[base + 2]
                try:
                    ch_tr_status = int(ch_tr_status_s, 16)
                except (ValueError, TypeError):
                    continue
                # Bit 11 is the parity error flag
                if ch_tr_status & (1 << 11):
                    parity_error_count += 1
                    if prn_str:
                        parity_error_prns.add(prn_str)
        g["range_parity_error_count"] = parity_error_count
        g["range_parity_error_prns"]  = sorted(parity_error_prns)
    else:
        g["range_parity_error_count"] = 0
        g["range_parity_error_prns"]  = []

    # ── ITDETECTSTATUS jamming / spoofing indicators ──────────────────────────
    itdet_df = df.filter(pl.col("log_name_upper").is_in(["ITDETECTSTATUS", "ITDETECTSTAT"]))
    if not itdet_df.is_empty():
        jamming_max:  int | None = None
        spoofing_max: int | None = None
        for r in itdet_df.to_dicts():
            parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
            # Jamming indicator at field position 1, spoofing indicator at position 2
            try:
                val = int(float(parts[1]))
                if 0 <= val <= 255:
                    jamming_max = val if jamming_max is None else max(jamming_max, val)
            except (ValueError, IndexError, TypeError):
                pass
            try:
                val = int(float(parts[2]))
                if 0 <= val <= 255:
                    spoofing_max = val if spoofing_max is None else max(spoofing_max, val)
            except (ValueError, IndexError, TypeError):
                pass
        g["jamming_indicator_max"]  = jamming_max
        g["spoofing_indicator_max"] = spoofing_max
    else:
        g["jamming_indicator_max"]  = None
        g["spoofing_indicator_max"] = None

    return g


def build_ins_index(df: pl.DataFrame) -> dict:
    """
    Pre-compute all INS/IMU facts needed for deterministic answers.
    Returns a dict stored in log_entry["ins"].
    """
    ins: dict = {}

    # ── INSPVAS ───────────────────────────────────────────────────────────────
    inspvas = df.filter(pl.col("log_name_upper") == "INSPVAS")
    if not inspvas.is_empty():
        rows = inspvas.to_dicts()
        statuses = []
        alignment_times = []
        solution_good_times = []
        convergence_times = []
        for r in rows:
            parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
            # INSPVAS: week, seconds, lat, lon, hgt, north_vel, east_vel, up_vel,
            #          roll, pitch, azimuth, status
            status = parts[-1] if parts else ""
            statuses.append(status)
            t = r.get("utc_time", "")
            if "INS_ALIGNMENT_COMPLETE" in status and not alignment_times:
                alignment_times.append(t)
            if "INS_SOLUTION_GOOD" in status and not solution_good_times:
                solution_good_times.append(t)
            if "INS_SOLUTION_GOOD" in status:
                convergence_times.append(t)

        ins["inspvas_count"]          = len(rows)
        ins["ins_status_counts"]      = dict(Counter(statuses))
        ins["ins_statuses_seen"]      = sorted(set(statuses))
        ins["first_alignment_utc"]    = alignment_times[0] if alignment_times else None
        ins["first_solution_good_utc"]= solution_good_times[0] if solution_good_times else None
        ins["solution_good_count"]    = statuses.count("INS_SOLUTION_GOOD")
        ins["solution_good_fraction"] = (
            round(statuses.count("INS_SOLUTION_GOOD") / len(statuses), 3)
            if statuses else 0.0
        )
        # Status changes (for stability check)
        changes = []
        prev = None
        for r, s in zip(rows, statuses):
            if s != prev:
                changes.append({"utc_time": r.get("utc_time", ""), "status": s})
                prev = s
        ins["status_changes"]   = changes
        ins["is_stable"]        = len(changes) <= 3  # rough heuristic

    else:
        ins["inspvas_count"]           = 0
        ins["ins_status_counts"]       = {}
        ins["ins_statuses_seen"]       = []
        ins["first_alignment_utc"]     = None
        ins["first_solution_good_utc"] = None
        ins["solution_good_count"]     = 0
        ins["solution_good_fraction"]  = 0.0
        ins["status_changes"]          = []
        ins["is_stable"]               = False

    # ── INSCONFIG ─────────────────────────────────────────────────────────────
    inscfg = df.filter(pl.col("log_name_upper") == "INSCONFIG")
    if not inscfg.is_empty():
        parts = [p.strip() for p in inscfg.row(0, named=True).get("fields_raw", "").split(",")]
        ins["ins_profile"] = parts[0] if parts else "Unknown"
    else:
        ins["ins_profile"] = None

    # ── INSCOVARIANCE / INSSTDEV — bias stability ─────────────────────────────
    for log_name in ["INSCOVARIANCE", "INSSTDEV"]:
        cov_df = df.filter(pl.col("log_name_upper") == log_name)
        if not cov_df.is_empty():
            gb_std_list = []
            ab_std_list = []
            for r in cov_df.to_dicts():
                parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
                # Try to pick gyro bias std and accel bias std fields
                try:
                    gb_std_list.append(float(parts[6]))   # gyro bias std (approx)
                    ab_std_list.append(float(parts[9]))   # accel bias std (approx)
                except (ValueError, IndexError):
                    pass
            ins["gyro_bias_stdev_max"]  = max(gb_std_list) if gb_std_list else None
            ins["accel_bias_stdev_max"] = max(ab_std_list) if ab_std_list else None
            break

    # ── RAWIMU / RAWIMUX ──────────────────────────────────────────────────────
    rawimu = df.filter(pl.col("log_name_upper").is_in(["RAWIMU", "RAWIMUX"]))
    if not rawimu.is_empty():
        sow_vals = rawimu["seconds"].to_list()
        gaps = [abs(b - a) for a, b in zip(sow_vals, sow_vals[1:])]
        expected_dt = statistics.median(gaps) if gaps else None
        spacing_issues = [g for g in gaps if expected_dt and abs(g - expected_dt) > 2 * expected_dt]
        ins["rawimu_count"]      = len(rawimu)
        ins["rawimu_expected_dt"]= round(expected_dt, 6) if expected_dt else None
        ins["rawimu_gap_count"]  = len(spacing_issues)

        # Vibration: stdev of accel z field
        accel_z_list = []
        for r in rawimu.to_dicts():
            parts = [p.strip() for p in r.get("fields_raw", "").split(",")]
            try:
                accel_z_list.append(float(parts[5]))   # z-accel (approx position)
            except (ValueError, IndexError):
                pass
        ins["accel_z_stdev"] = (
            round(statistics.stdev(accel_z_list), 4) if len(accel_z_list) > 1 else None
        )
    else:
        ins["rawimu_count"]       = 0
        ins["rawimu_gap_count"]   = 0
        ins["rawimu_expected_dt"] = None
        ins["accel_z_stdev"]      = None

    # ── ZUPT detection ────────────────────────────────────────────────────────
    zupt_df = df.filter(pl.col("log_name_upper") == "ZUPT")
    ins["zupt_count"] = len(zupt_df)
    ins["zupt_times"] = (
        zupt_df["utc_time"].head(10).to_list() if not zupt_df.is_empty() else []
    )

    # ── DMI / external odometer ───────────────────────────────────────────────
    dmi_df = df.filter(pl.col("log_name_upper").is_in(["TIMEDWHEELDATA", "WHEELSIZE", "DMI"]))
    ins["dmi_count"] = len(dmi_df)

    # ── INSSEED ───────────────────────────────────────────────────────────────
    seed_df = df.filter(pl.col("log_name_upper") == "INSSEED")
    ins["insseed_count"] = len(seed_df)

    # ── Dual antenna ALIGN updates ────────────────────────────────────────────
    align_df = df.filter(pl.col("log_name_upper").is_in(["HEADING", "HEADING2", "ALIGNBSLNENU"]))
    ins["align_update_count"] = len(align_df)

    # ── Resets ────────────────────────────────────────────────────────────────
    ins_reset_events = []
    rxevt = df.filter(pl.col("log_name_upper") == "RXSTATUSEVENT")
    if not rxevt.is_empty():
        for r in rxevt.to_dicts():
            if "INS" in r.get("fields_raw", "").upper() and "RESET" in r.get("fields_raw", "").upper():
                ins_reset_events.append(r.get("utc_time", ""))
    ins["reset_events"] = ins_reset_events

    return ins


# ── GNSS handlers ─────────────────────────────────────────────────────────────

def handle_firmware_version(entry: dict) -> dict:
    g = entry.get("gnss", {})
    fw = g.get("firmware_version")
    if not fw:
        return _no_data("VERSION")
    model = g.get("model", "N/A")
    hw    = g.get("hw_version", "N/A")
    return {"result": (
        f"**Firmware Version:** `{fw}`\n\n"
        f"| Field | Value |\n|---|---|\n"
        f"| Model | {model} |\n"
        f"| Hardware Version | {hw} |\n"
        f"| Software Version | {fw} |"
    )}


def handle_receiver_resets(entry: dict) -> dict:
    g = entry.get("gnss", {})
    resets = g.get("reset_events", [])
    if not resets:
        return {"result": "✅ **No receiver resets, reboots, or power interruptions** detected in the logs."}
    lines = "\n".join(f"- {t}" for t in resets)
    return {"result": f"⚠️ **{len(resets)} reset/power event(s) detected:**\n\n{lines}"}


def handle_satellite_tracking(entry: dict) -> dict:
    g = entry.get("gnss", {})
    count = g.get("bestpos_count", 0)
    if not count:
        return _no_data("BESTPOS")
    sol_counts = g.get("sol_status_counts", {})
    total = sum(sol_counts.values())
    computed = sol_counts.get("SOL_COMPUTED", 0)
    pct = round(100 * computed / total, 1) if total else 0
    rows = [[k, str(v), f"{100*v/total:.1f}%"] for k, v in sol_counts.items()]
    table = _md_table(["Solution Status", "Count", "% of records"], rows)
    verdict = "✅ Receiver is consistently tracking." if pct >= 90 else "⚠️ Intermittent tracking loss detected."
    return {"result": f"{verdict}\n\n{table}"}


def handle_time_to_first_fix(entry: dict) -> dict:
    g = entry.get("gnss", {})
    first_fix = g.get("first_fix_utc")
    if not first_fix:
        return {"result": "⚠️ No `SOL_COMPUTED` record found — receiver may never have achieved a valid fix in this log."}
    return {"result": (
        f"**First valid GNSS solution (SOL_COMPUTED):** `{first_fix}`\n\n"
        "*(Time-to-first-fix = time from log start to this timestamp.)*"
    )}


def handle_position_validity(entry: dict) -> dict:
    g = entry.get("gnss", {})
    counts = g.get("sol_status_counts", {})
    if not counts:
        return _no_data("BESTPOS")
    has_fix = "SOL_COMPUTED" in counts
    rows = [[k, str(v)] for k, v in counts.items()]
    table = _md_table(["Sol Status", "Records"], rows)
    verdict = "✅ Receiver achieved `SOL_COMPUTED`." if has_fix else "❌ Receiver did **not** achieve a valid position solution."
    return {"result": f"{verdict}\n\n{table}"}


def handle_position_type(entry: dict) -> dict:
    g = entry.get("gnss", {})
    counts = g.get("pos_type_counts", {})
    if not counts:
        return _no_data("BESTPOS")
    rows = [[k, str(v)] for k, v in sorted(counts.items(), key=lambda x: -x[1])]
    table = _md_table(["Position Type", "Records"], rows)
    return {"result": f"**GNSS Position Types observed:**\n\n{table}"}


def handle_position_type_change(entry: dict) -> dict:
    g = entry.get("gnss", {})
    changes = g.get("pos_type_changes", [])
    if len(changes) <= 1:
        pt = changes[0]["pos_type"] if changes else "N/A"
        return {"result": f"✅ Position type remained constant: **{pt}**"}
    rows = [[c["utc_time"], c["pos_type"]] for c in changes]
    table = _md_table(["UTC Time", "Position Type"], rows)
    return {"result": f"⚠️ Position type changed **{len(changes)-1} time(s)**:\n\n{table}"}


def handle_solution_degradation(entry: dict) -> dict:
    g = entry.get("gnss", {})
    periods = g.get("invalid_periods", [])
    if not periods:
        return {"result": "✅ No periods of invalid or degraded solution detected."}
    rows = [[p["start"], p["end"]] for p in periods[:20]]
    table = _md_table(["Start UTC", "End UTC"], rows)
    suffix = f"\n\n*({len(periods) - 20} more not shown)*" if len(periods) > 20 else ""
    return {"result": f"⚠️ **{len(periods)} degraded/invalid solution period(s):**\n\n{table}{suffix}"}


def handle_satellite_count(entry: dict) -> dict:
    g = entry.get("gnss", {})
    mn, mx, avg = g.get("num_svs_min"), g.get("num_svs_max"), g.get("num_svs_mean")
    if mn is None:
        return _no_data("BESTPOS")
    return {"result": (
        f"**Satellite count (from BESTPOS):**\n\n"
        f"| Metric | Value |\n|---|---|\n"
        f"| Minimum | {mn} |\n"
        f"| Maximum | {mx} |\n"
        f"| Average | {avg} |"
    )}


def handle_sat_count_sufficiency(entry: dict) -> dict:
    g = entry.get("gnss", {})
    mn = g.get("num_svs_min")
    pos_types = g.get("pos_types_seen", [])
    if mn is None:
        return _no_data("BESTPOS")
    rtk_types = {"NARROW_INT", "WIDE_INT", "L1_INT", "L1_FLOAT"}
    needs_rtk = bool(rtk_types & set(pos_types))
    min_needed = 5 if needs_rtk else 4
    ok = mn >= min_needed
    verdict = f"✅ Minimum SVs ({mn}) is sufficient." if ok else f"⚠️ Minimum SVs ({mn}) is below recommended {min_needed} for {', '.join(pos_types)}."
    return {"result": f"{verdict}\n\n- Min SVs tracked: **{mn}**\n- Solution types used: {', '.join(pos_types) or 'N/A'}"}


def handle_constellation_tracking(entry: dict) -> dict:
    g = entry.get("gnss", {})
    seen = g.get("constellations_seen", [])
    const_map = {"G": "GPS", "R": "GLONASS", "E": "Galileo", "C": "BeiDou", "S": "SBAS", "J": "QZSS"}
    decoded = [const_map.get(c, c) for c in seen]
    if not decoded:
        return {"result": "⚠️ No TRACKSTAT data — cannot determine which constellations are being tracked."}
    return {"result": f"**Constellations tracked:** {', '.join(decoded)}\n\nDetected from PRN prefixes in TRACKSTAT."}


def handle_satellite_dropouts(entry: dict) -> dict:
    g = entry.get("gnss", {})
    low_cno = g.get("low_cno_events", 0)
    if g.get("cno_min") is None:
        return _no_data("TRACKSTAT")
    verdict = "⚠️ Frequent signal dropouts detected." if low_cno > 10 else "✅ Signal appears stable with few or no dropouts."
    return {"result": (
        f"{verdict}\n\n"
        f"- Observations with C/N0 < 10 dB-Hz (proxy for dropout): **{low_cno}**\n"
        f"- C/N0 min: **{_fmt(g.get('cno_min'), 1)} dB-Hz**\n"
        f"- C/N0 mean: **{_fmt(g.get('cno_mean'), 1)} dB-Hz**"
    )}


def handle_cno_values(entry: dict) -> dict:
    g = entry.get("gnss", {})
    if g.get("cno_min") is None:
        return _no_data("TRACKSTAT")
    return {"result": (
        f"**C/N0 values (from TRACKSTAT):**\n\n"
        f"| Metric | Value |\n|---|---|\n"
        f"| Min | {_fmt(g.get('cno_min'), 1)} dB-Hz |\n"
        f"| Max | {_fmt(g.get('cno_max'), 1)} dB-Hz |\n"
        f"| Mean | {_fmt(g.get('cno_mean'), 1)} dB-Hz |\n"
        f"| Std Dev | {_fmt(g.get('cno_stdev'), 2)} dB-Hz |"
    )}


def handle_cno_stability(entry: dict) -> dict:
    g = entry.get("gnss", {})
    stdev = g.get("cno_stdev")
    if stdev is None:
        return _no_data("TRACKSTAT")
    stable = stdev < 3.0
    verdict = f"✅ C/N0 is stable (σ = {_fmt(stdev, 2)} dB-Hz)." if stable else f"⚠️ C/N0 shows significant fluctuation (σ = {_fmt(stdev, 2)} dB-Hz > 3.0 threshold)."
    return {"result": f"{verdict}\n\n- C/N0 range: **{_fmt(g.get('cno_min'),1)} – {_fmt(g.get('cno_max'),1)} dB-Hz**"}


def handle_signal_blockage(entry: dict) -> dict:
    g = entry.get("gnss", {})
    low_cno = g.get("low_cno_events", 0)
    high_dop = len(g.get("high_dop_periods", []))
    if g.get("cno_min") is None:
        return _no_data("TRACKSTAT")
    indicators = []
    if low_cno > 10:
        indicators.append(f"- {low_cno} low-C/N0 observations suggest signal masking or blockage")
    if high_dop > 0:
        indicators.append(f"- {high_dop} high-PDOP epochs suggest poor satellite geometry (possible blockage)")
    if not indicators:
        return {"result": "✅ No strong evidence of signal blockage, masking, or multipath."}
    return {"result": "⚠️ **Possible signal blockage / multipath indicators:**\n\n" + "\n".join(indicators)}


def handle_dop_values(entry: dict) -> dict:
    g = entry.get("gnss", {})
    if g.get("pdop_min") is None:
        return _no_data("PSRDOP/PSRDOP2")
    return {"result": (
        f"**DOP values (from PSRDOP):**\n\n"
        f"| DOP | Min | Max | Mean |\n|---|---|---|---|\n"
        f"| PDOP | {_fmt(g['pdop_min'],2)} | {_fmt(g['pdop_max'],2)} | {_fmt(g['pdop_mean'],2)} |\n"
        f"| HDOP | {_fmt(g['hdop_min'],2)} | {_fmt(g['hdop_max'],2)} | — |\n"
        f"| VDOP | {_fmt(g['vdop_min'],2)} | {_fmt(g['vdop_max'],2)} | — |"
    )}


def handle_dop_degradation(entry: dict) -> dict:
    g = entry.get("gnss", {})
    periods = g.get("high_dop_periods", [])
    if not periods:
        return {"result": "✅ PDOP remained within acceptable limits (< 4.0) throughout the log."}
    sample = "\n".join(f"- {t}" for t in periods[:10])
    suffix = f"\n*... and {len(periods)-10} more epochs.*" if len(periods) > 10 else ""
    return {"result": f"⚠️ **{len(periods)} epoch(s) with PDOP > 4.0:**\n\n{sample}{suffix}"}


def handle_antenna_status(entry: dict) -> dict:
    events = entry.get("events", {})
    open_  = events.get("antenna_open", [])
    short_ = events.get("antenna_shorted", [])
    if not open_ and not short_:
        return {"result": "✅ No antenna open-circuit or short-circuit events detected."}
    lines = []
    if open_:
        lines.append(f"**Antenna open-circuit:** {len(open_)} event(s)\n" +
                     "\n".join(f"  - {e['utc_time']}" for e in open_[:5]))
    if short_:
        lines.append(f"**Antenna short-circuit:** {len(short_)} event(s)\n" +
                     "\n".join(f"  - {e['utc_time']}" for e in short_[:5]))
    return {"result": "⚠️ **Antenna fault events detected:**\n\n" + "\n\n".join(lines)}


def handle_antenna_voltage(entry: dict) -> dict:
    # Antenna voltage is embedded in RXSTATUS AUX1 bits — surface what we can
    events = entry.get("events", {})
    open_  = events.get("antenna_open", [])
    short_ = events.get("antenna_shorted", [])
    if not open_ and not short_:
        return {"result": "✅ No antenna supply voltage issues (open/short) detected in RXSTATUS."}
    return {"result": (
        f"⚠️ Antenna supply issues detected:\n"
        f"- Open-circuit events: **{len(open_)}**\n"
        f"- Short-circuit events: **{len(short_)}**\n\n"
        "Check physical antenna connection and LNA power supply."
    )}


def handle_diff_corrections(entry: dict) -> dict:
    g = entry.get("gnss", {})
    sbas   = g.get("sbasinfo_count", 0)
    rtcm   = g.get("rtcmrecv_count", 0)
    diff   = g.get("diffstat_count", 0)
    rtk    = g.get("rtkstatus_count", 0)
    total  = sbas + rtcm + diff + rtk
    if total == 0:
        return {"result": "⚠️ No differential correction logs (SBASINFO, RTCMRECV, DIFFSTAT, RTKSTATUS) found."}
    return {"result": (
        f"**Differential correction records found:**\n\n"
        f"| Log | Records |\n|---|---|\n"
        f"| SBASINFO | {sbas} |\n"
        f"| RTCMRECV | {rtcm} |\n"
        f"| DIFFSTAT | {diff} |\n"
        f"| RTKSTATUS | {rtk} |"
    )}


def handle_position_stdev(entry: dict) -> dict:
    g = entry.get("gnss", {})
    mn = g.get("stdev_lat_min")
    mx = g.get("stdev_lat_max")
    avg = g.get("stdev_lat_mean")
    if mn is None:
        return _no_data("BESTPOS")
    verdict = "⚠️ High position uncertainty detected." if mx and mx > 1.0 else "✅ Position standard deviation within normal bounds."
    return {"result": (
        f"{verdict}\n\n"
        f"**Latitude σ (m) from BESTPOS:**\n\n"
        f"| Metric | Value |\n|---|---|\n"
        f"| Min | {_fmt(mn, 4)} m |\n"
        f"| Max | {_fmt(mx, 4)} m |\n"
        f"| Mean | {_fmt(avg, 4)} m |"
    )}


def handle_velocity_consistency(entry: dict) -> dict:
    g = entry.get("gnss", {})
    mn = g.get("speed_min")
    mx = g.get("speed_max")
    avg = g.get("speed_mean")
    if mn is None:
        return _no_data("BESTVEL")
    plausible = mx is not None and mx < 200  # >200 m/s would be implausible for most platforms
    verdict = "✅ Velocity outputs appear physically plausible." if plausible else "⚠️ Extremely high velocities detected — check for output errors."
    return {"result": (
        f"{verdict}\n\n"
        f"**Horizontal speed (m/s) from BESTVEL:**\n\n"
        f"| Metric | Value |\n|---|---|\n"
        f"| Min | {_fmt(mn, 2)} m/s |\n"
        f"| Max | {_fmt(mx, 2)} m/s |\n"
        f"| Mean | {_fmt(avg, 2)} m/s |"
    )}


# ── New GNSS handlers (RF interference, antenna config, diff, latency, measurement, parity) ──

def handle_rf_interference(entry: dict) -> dict:
    events = entry.get("events", {})
    g      = entry.get("gnss", {})
    jamming  = events.get("jamming", [])
    spoofing = events.get("spoofing", [])
    jam_max  = g.get("jamming_indicator_max")
    spf_max  = g.get("spoofing_indicator_max")
    has_events = bool(jamming or spoofing or jam_max is not None or spf_max is not None)
    if not has_events:
        return {"result": "✅ No RF interference, jamming, or spoofing indicators detected in the logs."}
    lines = []
    if jamming:
        lines.append(f"**Jamming events (RXSTATUS bit 15):** {len(jamming)}")
        for e in jamming[:5]:
            lines.append(f"  - {e.get('utc_time', '')}")
    if spoofing:
        lines.append(f"**Spoofing events (RXSTATUS bit 9):** {len(spoofing)}")
        for e in spoofing[:5]:
            lines.append(f"  - {e.get('utc_time', '')}")
    if jam_max is not None:
        lines.append(f"**Max jamming indicator (ITDETECTSTATUS):** {jam_max}/255")
    if spf_max is not None:
        lines.append(f"**Max spoofing indicator (ITDETECTSTATUS):** {spf_max}/255")
    return {"result": "⚠️ **RF interference / jamming / spoofing indicators detected:**\n\n" + "\n".join(lines)}


def handle_antenna_config(entry: dict) -> dict:
    g = entry.get("gnss", {})
    model = g.get("antenna_model")
    if not model:
        return _no_data("ANTENNAINFO / SETANTENNA")
    h = g.get("antenna_offset_h")
    e = g.get("antenna_offset_e")
    n = g.get("antenna_offset_n")
    return {"result": (
        f"**Antenna configuration (from ANTENNAINFO / SETANTENNA):**\n\n"
        f"| Field | Value |\n|---|---|\n"
        f"| Antenna Model | {model} |\n"
        f"| Vertical Offset (H) | {_fmt(h, 4)} m |\n"
        f"| East Offset (E) | {_fmt(e, 4)} m |\n"
        f"| North Offset (N) | {_fmt(n, 4)} m |"
    )}


def handle_diff_applied(entry: dict) -> dict:
    g = entry.get("gnss", {})
    applied = g.get("diff_applied_count", 0)
    rejected = g.get("diff_rejected_count", 0)
    total = applied + rejected
    if total == 0:
        return _no_data("DIFFSTAT")
    pct = round(100 * applied / total, 1) if total else 0
    verdict = "✅ Corrections applied consistently." if pct >= 90 else "⚠️ Corrections applied intermittently."
    return {"result": (
        f"{verdict}\n\n"
        f"| Metric | Value |\n|---|---|\n"
        f"| Applied | {applied} ({pct}%) |\n"
        f"| Rejected | {rejected} |\n"
        f"| Total DIFFSTAT records | {total} |"
    )}


def handle_diff_rejected(entry: dict) -> dict:
    g = entry.get("gnss", {})
    rejected = g.get("diff_rejected_count", 0)
    reasons  = g.get("diff_rejection_reasons", [])
    total    = g.get("diff_applied_count", 0) + rejected
    if total == 0:
        return _no_data("DIFFSTAT")
    if rejected == 0:
        return {"result": "✅ No differential correction rejections detected."}
    reason_str = ", ".join(f"`{r}`" for r in reasons) if reasons else "N/A"
    return {"result": (
        f"⚠️ **{rejected} correction rejection(s) detected.**\n\n"
        f"- Rejection reason codes: {reason_str}\n"
        f"- Total DIFFSTAT records: {total}"
    )}


def handle_correction_latency(entry: dict) -> dict:
    g = entry.get("gnss", {})
    latencies = g.get("correction_latency_values", [])
    if not latencies:
        return _no_data("DIFFSTAT")
    mn  = min(latencies)
    mx  = max(latencies)
    avg = round(sum(latencies) / len(latencies), 3)
    verdict = "✅ Correction latency within normal bounds (< 10 s)." if mx < 10 else "⚠️ High correction latency detected."
    return {"result": (
        f"{verdict}\n\n"
        f"**Correction age / latency (from DIFFSTAT):**\n\n"
        f"| Metric | Value |\n|---|---|\n"
        f"| Min | {_fmt(mn, 3)} s |\n"
        f"| Max | {_fmt(mx, 3)} s |\n"
        f"| Mean | {_fmt(avg, 3)} s |\n"
        f"| Samples | {len(latencies)} |"
    )}


def handle_measurement_health(entry: dict) -> dict:
    g = entry.get("gnss", {})
    count = g.get("range_records", 0)
    if count == 0:
        return _no_data("RANGE / RANGECMP")
    verdict = "✅ RANGE/RANGECMP records present — pseudorange and carrier phase data available." if count > 0 else "⚠️ No measurement records found."
    return {"result": (
        f"{verdict}\n\n"
        f"- RANGE / RANGECMP records: **{count}**\n\n"
        "*For detailed per-satellite measurement health, use the query_log tool to inspect individual RANGE records.*"
    )}


def handle_parity_errors(entry: dict) -> dict:
    g = entry.get("gnss", {})
    count = g.get("range_parity_error_count", 0)
    prns  = g.get("range_parity_error_prns", [])
    if g.get("range_records", 0) == 0:
        return _no_data("RANGE / RANGECMP")
    if count == 0:
        return {"result": "✅ No parity errors detected in RANGE/RANGECMP channel status words."}
    prn_str = ", ".join(prns[:20]) if prns else "N/A"
    suffix  = f" *(and {len(prns) - 20} more)*" if len(prns) > 20 else ""
    return {"result": (
        f"⚠️ **{count} parity error(s) detected** (bit 11 of channel tracking status word).\n\n"
        f"- Affected PRNs: {prn_str}{suffix}"
    )}


# ── INS handlers ──────────────────────────────────────────────────────────────

def handle_ins_resets(entry: dict) -> dict:
    ins = entry.get("ins", {})
    resets = ins.get("reset_events", [])
    if not resets:
        return {"result": "✅ No INS resets or power cycles detected."}
    lines = "\n".join(f"- {t}" for t in resets)
    return {"result": f"⚠️ **{len(resets)} INS reset/power cycle(s):**\n\n{lines}"}


def handle_ins_alignment(entry: dict) -> dict:
    ins = entry.get("ins", {})
    t   = ins.get("first_alignment_utc")
    if not t:
        return {"result": "⚠️ `INS_ALIGNMENT_COMPLETE` was **not** reached in this log."}
    return {"result": f"✅ **INS alignment complete** at: `{t}`"}


def handle_ins_solution_good(entry: dict) -> dict:
    ins = entry.get("ins", {})
    t   = ins.get("first_solution_good_utc")
    if not t:
        return {"result": "⚠️ `INS_SOLUTION_GOOD` was **not** reached in this log."}
    return {"result": f"✅ **INS_SOLUTION_GOOD** first reached at: `{t}`"}


def handle_ins_solution_stable(entry: dict) -> dict:
    ins = entry.get("ins", {})
    frac = ins.get("solution_good_fraction", 0)
    stable = ins.get("is_stable", False)
    changes = ins.get("status_changes", [])
    pct = round(frac * 100, 1)
    verdict = "✅ INS solution remained stable in INS_SOLUTION_GOOD." if stable else "⚠️ INS solution status changed multiple times."
    rows = [[c["utc_time"], c["status"]] for c in changes]
    table = _md_table(["UTC Time", "Status"], rows)
    return {"result": (
        f"{verdict}\n\n"
        f"- Time in INS_SOLUTION_GOOD: **{pct}%** of INSPVAS records\n\n"
        f"**Status transitions:**\n{table}"
    )}


def handle_ins_solution_type(entry: dict) -> dict:
    ins = entry.get("ins", {})
    statuses = ins.get("ins_statuses_seen", [])
    if not statuses:
        return _no_data("INSPVAS")
    high = [s for s in statuses if "GOOD" in s or "HIGH" in s]
    low  = [s for s in statuses if "LOW" in s or "POOR" in s or "ALIGNING" in s]
    changed = len(statuses) > 1
    verdict = "⚠️ Solution type changed between accuracy levels." if changed else "✅ Solution type was constant."
    return {"result": (
        f"{verdict}\n\n"
        f"- High-accuracy statuses: {', '.join(high) or 'None'}\n"
        f"- Low-accuracy statuses: {', '.join(low) or 'None'}\n"
        f"- All statuses seen: {', '.join(statuses)}"
    )}


def handle_ins_convergence(entry: dict) -> dict:
    ins = entry.get("ins", {})
    t   = ins.get("first_solution_good_utc")
    if not t:
        return {"result": "⚠️ System never reached convergence (INS_SOLUTION_GOOD) in this log."}
    return {"result": f"**System convergence (INS_SOLUTION_GOOD) first achieved:** `{t}`"}


def handle_ins_convergence_flag(entry: dict) -> dict:
    ins = entry.get("ins", {})
    frac = ins.get("solution_good_fraction", 0)
    pct = round(frac * 100, 1)
    all_good = pct >= 99.0
    verdict = f"✅ INS_SOLUTION_GOOD for entire dataset ({pct}%)." if all_good else f"⚠️ INS_SOLUTION_GOOD for **{pct}%** of dataset — not the full collection."
    return {"result": verdict}


def handle_ins_align_method(entry: dict) -> dict:
    ins = entry.get("ins", {})
    statuses = ins.get("ins_statuses_seen", [])
    align_status = ins.get("first_alignment_utc")
    if not align_status:
        return {"result": "⚠️ No alignment detected — cannot determine alignment method."}
    # Infer method from status sequence
    if any("KINEMATIC" in s for s in statuses):
        method = "Kinematic alignment (moving)"
    elif any("STATIC" in s for s in statuses):
        method = "Static alignment"
    else:
        method = "Standard alignment (check INSCONFIG for method)"
    return {"result": f"**Alignment method:** {method}\n\nAlignment completed at: `{align_status}`"}


def handle_ins_initial_biases(entry: dict) -> dict:
    ins = entry.get("ins", {})
    gb = ins.get("gyro_bias_stdev_max")
    ab = ins.get("accel_bias_stdev_max")
    if gb is None and ab is None:
        return {"result": "⚠️ No INSCOVARIANCE/INSSTDEV data — cannot assess initial bias quality."}
    verdict = "✅ Initial biases appear reasonable." if (gb or 0) < 0.01 else "⚠️ High gyro bias standard deviation — verify static initialisation."
    return {"result": (
        f"{verdict}\n\n"
        f"| Bias | Max σ |\n|---|---|\n"
        f"| Gyro bias std | {_fmt(gb, 6)} |\n"
        f"| Accel bias std | {_fmt(ab, 6)} |"
    )}


def handle_ins_static_biases(entry: dict) -> dict:
    ins = entry.get("ins", {})
    statuses = ins.get("ins_status_counts", {})
    had_static = any("ALIGNING" in s for s in statuses)
    zupt_count = ins.get("zupt_count", 0)
    if had_static or zupt_count > 0:
        return {"result": f"✅ Evidence of static bias estimation: {'ALIGNING status observed' if had_static else ''} {'ZUPTs: ' + str(zupt_count) if zupt_count else ''}"}
    return {"result": "⚠️ No clear evidence of static bias estimation (no ALIGNING status or ZUPTs). Check initialisation conditions."}


def handle_ins_undetected_motion(entry: dict) -> dict:
    ins = entry.get("ins", {})
    accel_stdev = ins.get("accel_z_stdev")
    if accel_stdev is None:
        return {"result": "⚠️ No raw IMU data — cannot assess whether motion was present during static initialisation."}
    threshold = 500   # counts (raw IMU units)
    has_motion = accel_stdev > threshold
    verdict = f"⚠️ Possible undetected motion during initialisation (accel z σ = {_fmt(accel_stdev, 0)})." if has_motion else f"✅ No significant motion detected during initialisation (accel z σ = {_fmt(accel_stdev, 0)})."
    return {"result": verdict}


def handle_ins_profile(entry: dict) -> dict:
    ins = entry.get("ins", {})
    profile = ins.get("ins_profile")
    if not profile:
        return {"result": "⚠️ No INSCONFIG record found — INS profile unknown."}
    return {"result": f"**INS Profile configured:** `{profile}`"}


def handle_ins_profile_suitability(entry: dict) -> dict:
    ins = entry.get("ins", {})
    profile = ins.get("ins_profile")
    if not profile:
        return {"result": "⚠️ INS profile unknown (no INSCONFIG). Cannot assess suitability."}
    # Basic guidance (user should cross-check with NovAtel docs)
    suitability_notes = {
        "AUTOMOTIVE":      "Suitable for land vehicles. Not recommended for airborne or marine.",
        "GENERAL":         "General purpose — appropriate for most survey applications.",
        "LAND":            "Optimised for land vehicles with lower dynamics.",
        "AIR":             "Optimised for airborne platforms.",
        "MARINE":          "Optimised for vessel/marine applications.",
        "HUMAN":           "Designed for pedestrian use.",
    }
    note = suitability_notes.get(profile.upper(), "Profile not in standard lookup — verify against NovAtel documentation.")
    return {"result": f"**Profile:** `{profile}`\n\n**Guidance:** {note}"}


def handle_ins_seed(entry: dict) -> dict:
    ins = entry.get("ins", {})
    count = ins.get("insseed_count", 0)
    if count:
        return {"result": f"✅ **INSSEED** was enabled — {count} INSSEED record(s) found."}
    return {"result": "ℹ️ **INSSEED** was **not** enabled (no INSSEED records found)."}


def handle_zupts(entry: dict) -> dict:
    ins = entry.get("ins", {})
    count = ins.get("zupt_count", 0)
    times = ins.get("zupt_times", [])
    if not count:
        return {"result": "ℹ️ No ZUPT (Zero-velocity Update) records found in this dataset."}
    lines = "\n".join(f"- {t}" for t in times)
    suffix = f"\n*({count - len(times)} more not shown)*" if count > len(times) else ""
    return {"result": f"✅ **{count} ZUPT(s) detected:**\n\n{lines}{suffix}"}


def handle_dmi_updates(entry: dict) -> dict:
    ins = entry.get("ins", {})
    count = ins.get("dmi_count", 0)
    if count:
        return {"result": f"✅ **{count} DMI / external odometer record(s)** found (TIMEDWHEELDATA / WHEELSIZE)."}
    return {"result": "ℹ️ No DMI or external odometer update records found."}


def handle_align_updates(entry: dict) -> dict:
    ins = entry.get("ins", {})
    g   = entry.get("gnss", {})
    count = ins.get("align_update_count", 0)
    pos_types = g.get("pos_types_seen", [])
    integer_types = {"NARROW_INT", "WIDE_INT", "L1_INT"}
    had_integer = bool(integer_types & set(pos_types))
    if count == 0:
        msg = "⚠️ No dual-antenna ALIGN updates (HEADING/HEADING2) found."
        if not had_integer:
            msg += "\n\n⚠️ GNSS position type also did **not** reach integer ambiguity — verify RTK baseline."
        return {"result": msg}
    return {"result": f"✅ **{count} dual-antenna ALIGN update record(s)** found."}


def handle_ins_pos_type_change(entry: dict) -> dict:
    g       = entry.get("gnss", {})
    changes = g.get("pos_type_changes", [])
    integer_types = {"NARROW_INT", "WIDE_INT", "L1_INT"}
    had_integer = any(c["pos_type"] in integer_types for c in changes)
    if not changes:
        return _no_data("BESTPOS")
    rows = [[c["utc_time"], c["pos_type"]] for c in changes]
    table = _md_table(["UTC Time", "Position Type"], rows)
    alert = "\n\n⚠️ Integer ambiguity was **never** achieved." if not had_integer else "\n\n✅ Integer ambiguity types were achieved."
    return {"result": f"**Position type timeline:**\n\n{table}{alert}"}


def handle_ins_sat_count(entry: dict) -> dict:
    # Same as GNSS sat count but framed in INS context
    return handle_satellite_count(entry)


def handle_ins_stdev_comparison(entry: dict) -> dict:
    return handle_position_stdev(entry)


def handle_ins_bias_stability(entry: dict) -> dict:
    ins = entry.get("ins", {})
    gb  = ins.get("gyro_bias_stdev_max")
    ab  = ins.get("accel_bias_stdev_max")
    if gb is None:
        return {"result": "⚠️ No INSCOVARIANCE/INSSTDEV data available for bias stability assessment."}
    stable = (gb or 0) < 0.005 and (ab or 0) < 0.01
    verdict = "✅ INS biases appear stable during steady-state operation." if stable else "⚠️ INS biases show elevated variability — may indicate dynamics, vibration, or poor convergence."
    return {"result": (
        f"{verdict}\n\n"
        f"| Bias | Max σ |\n|---|---|\n"
        f"| Gyro | {_fmt(gb, 6)} |\n"
        f"| Accel | {_fmt(ab, 6)} |"
    )}


def handle_gnss_ins_trajectory(entry: dict) -> dict:
    g   = entry.get("gnss", {})
    ins = entry.get("ins", {})
    if not g.get("bestpos_count") or not ins.get("inspvas_count"):
        return {"result": "⚠️ Both BESTPOS and INSPVAS are required for trajectory comparison — one or both are missing."}
    frac = ins.get("solution_good_fraction", 0)
    pct  = round(frac * 100, 1)
    verdict = "✅ INS solution was good for most of the dataset — trajectories should closely agree." if pct >= 90 else f"⚠️ INS_SOLUTION_GOOD only {pct}% of the time — trajectories may diverge during poor INS periods."
    return {"result": (
        f"{verdict}\n\n"
        f"- BESTPOS records: {g['bestpos_count']}\n"
        f"- INSPVAS records: {ins['inspvas_count']}\n"
        f"- INS_SOLUTION_GOOD: {pct}% of INSPVAS"
    )}


def handle_imu_spacing(entry: dict) -> dict:
    ins = entry.get("ins", {})
    count  = ins.get("rawimu_count", 0)
    gaps   = ins.get("rawimu_gap_count", 0)
    dt     = ins.get("rawimu_expected_dt")
    if not count:
        return _no_data("RAWIMU/RAWIMUX")
    verdict = f"✅ IMU data spacing is regular." if gaps == 0 else f"⚠️ {gaps} spacing anomaly/anomalies detected."
    return {"result": (
        f"{verdict}\n\n"
        f"- Total IMU records: **{count}**\n"
        f"- Expected Δt: **{_fmt(dt, 4)} s**\n"
        f"- Spacing anomalies (>2× expected Δt): **{gaps}**"
    )}


def handle_imu_vibration(entry: dict) -> dict:
    ins = entry.get("ins", {})
    stdev = ins.get("accel_z_stdev")
    if stdev is None:
        return _no_data("RAWIMU/RAWIMUX")
    # High stdev indicates vibration
    has_vibration = stdev > 1000
    verdict = f"⚠️ Significant vibration present (accel z σ = {_fmt(stdev, 0)})." if has_vibration else f"✅ Low vibration levels (accel z σ = {_fmt(stdev, 0)})."
    return {"result": verdict}


def handle_ins_bias_drift(entry: dict) -> dict:
    ins = entry.get("ins", {})
    gb  = ins.get("gyro_bias_stdev_max")
    stdev_accel = ins.get("accel_z_stdev")
    if gb is None:
        return {"result": "⚠️ No INSCOVARIANCE data available to assess bias drift under vibration."}
    has_vibration = stdev_accel and stdev_accel > 1000
    has_drift     = (gb or 0) > 0.005
    if has_vibration and has_drift:
        return {"result": f"⚠️ **Bias drift during vibration** likely — elevated gyro bias σ ({_fmt(gb, 6)}) correlates with vibration (accel z σ = {_fmt(stdev_accel, 0)})."}
    return {"result": f"✅ No clear bias drift during vibration changes detected (gyro bias σ = {_fmt(gb, 6)})."}


# ── Dispatch table ─────────────────────────────────────────────────────────────
# Maps intent → handler function.
# Add or override entries here without touching process_query.

from src.intent_router import (
    INTENT_FIRMWARE_VERSION, INTENT_FIRMWARE_ISSUES,
    INTENT_RECEIVER_RESETS, INTENT_SATELLITE_TRACKING,
    INTENT_TIME_TO_FIRST_FIX, INTENT_POSITION_VALIDITY, INTENT_POSITION_TYPE,
    INTENT_POSITION_TYPE_CHANGE, INTENT_SOLUTION_DEGRADATION, INTENT_SATELLITE_COUNT,
    INTENT_SAT_COUNT_SUFFICIENCY, INTENT_CONSTELLATION_TRACKING, INTENT_SATELLITE_DROPOUTS,
    INTENT_CNO_VALUES, INTENT_CNO_STABILITY, INTENT_SIGNAL_BLOCKAGE, INTENT_DOP_VALUES,
    INTENT_DOP_DEGRADATION, INTENT_RF_INTERFERENCE, INTENT_ANTENNA_STATUS, INTENT_ANTENNA_VOLTAGE,
    INTENT_ANTENNA_CONFIG, INTENT_DIFF_CORRECTIONS, INTENT_DIFF_APPLIED, INTENT_DIFF_REJECTED,
    INTENT_CORRECTION_LATENCY, INTENT_MEASUREMENT_HEALTH, INTENT_PARITY_ERRORS,
    INTENT_POSITION_STDEV, INTENT_VELOCITY_CONSISTENCY,
    INTENT_INS_RESETS, INTENT_INS_ALIGNMENT,
    INTENT_INS_SOLUTION_GOOD, INTENT_INS_SOLUTION_STABLE, INTENT_INS_SOLUTION_TYPE,
    INTENT_INS_CONVERGENCE, INTENT_INS_CONVERGENCE_FLAG, INTENT_INS_ALIGN_METHOD,
    INTENT_INS_INITIAL_BIASES, INTENT_INS_STATIC_BIASES, INTENT_INS_UNDETECTED_MOTION,
    INTENT_INS_PROFILE, INTENT_INS_PROFILE_SUITABILITY, INTENT_INS_SEED,
    INTENT_ZUPTS, INTENT_DMI_UPDATES, INTENT_ALIGN_UPDATES, INTENT_INS_POS_TYPE_CHANGE,
    INTENT_INS_SAT_COUNT, INTENT_INS_STDEV_COMPARISON, INTENT_INS_BIAS_STABILITY,
    INTENT_GNSS_INS_TRAJECTORY, INTENT_IMU_SPACING, INTENT_IMU_VIBRATION,
    INTENT_INS_BIAS_DRIFT,
)

# ── Tier 1: LOG_ONLY — answered entirely from the parsed log file ──────────────
HANDLER_DISPATCH: dict = {
    INTENT_FIRMWARE_VERSION:       handle_firmware_version,
    INTENT_RECEIVER_RESETS:        handle_receiver_resets,
    INTENT_SATELLITE_TRACKING:     handle_satellite_tracking,
    INTENT_TIME_TO_FIRST_FIX:      handle_time_to_first_fix,
    INTENT_POSITION_VALIDITY:      handle_position_validity,
    INTENT_POSITION_TYPE:          handle_position_type,
    INTENT_POSITION_TYPE_CHANGE:   handle_position_type_change,
    INTENT_SOLUTION_DEGRADATION:   handle_solution_degradation,
    INTENT_SATELLITE_COUNT:        handle_satellite_count,
    INTENT_SAT_COUNT_SUFFICIENCY:  handle_sat_count_sufficiency,
    INTENT_CONSTELLATION_TRACKING: handle_constellation_tracking,
    INTENT_SATELLITE_DROPOUTS:     handle_satellite_dropouts,
    INTENT_CNO_VALUES:             handle_cno_values,
    INTENT_CNO_STABILITY:          handle_cno_stability,
    INTENT_SIGNAL_BLOCKAGE:        handle_signal_blockage,
    INTENT_DOP_VALUES:             handle_dop_values,
    INTENT_DOP_DEGRADATION:        handle_dop_degradation,
    INTENT_RF_INTERFERENCE:        handle_rf_interference,
    INTENT_ANTENNA_STATUS:         handle_antenna_status,
    INTENT_ANTENNA_VOLTAGE:        handle_antenna_voltage,
    INTENT_DIFF_CORRECTIONS:       handle_diff_corrections,
    INTENT_POSITION_STDEV:         handle_position_stdev,
    INTENT_VELOCITY_CONSISTENCY:   handle_velocity_consistency,
    INTENT_INS_RESETS:             handle_ins_resets,
    INTENT_INS_ALIGNMENT:          handle_ins_alignment,
    INTENT_INS_SOLUTION_GOOD:      handle_ins_solution_good,
    INTENT_INS_SOLUTION_STABLE:    handle_ins_solution_stable,
    INTENT_INS_SOLUTION_TYPE:      handle_ins_solution_type,
    INTENT_INS_CONVERGENCE:        handle_ins_convergence,
    INTENT_INS_CONVERGENCE_FLAG:   handle_ins_convergence_flag,
    INTENT_INS_ALIGN_METHOD:       handle_ins_align_method,
    INTENT_INS_INITIAL_BIASES:     handle_ins_initial_biases,
    INTENT_INS_STATIC_BIASES:      handle_ins_static_biases,
    INTENT_INS_UNDETECTED_MOTION:  handle_ins_undetected_motion,
    INTENT_INS_PROFILE:            handle_ins_profile,
    INTENT_INS_SEED:               handle_ins_seed,
    INTENT_ZUPTS:                  handle_zupts,
    INTENT_INS_POS_TYPE_CHANGE:    handle_ins_pos_type_change,
    INTENT_INS_SAT_COUNT:          handle_ins_sat_count,
    INTENT_INS_STDEV_COMPARISON:   handle_ins_stdev_comparison,
    INTENT_INS_BIAS_STABILITY:     handle_ins_bias_stability,
    INTENT_GNSS_INS_TRAJECTORY:    handle_gnss_ins_trajectory,
    INTENT_IMU_SPACING:            handle_imu_spacing,
    INTENT_IMU_VIBRATION:          handle_imu_vibration,
    INTENT_INS_BIAS_DRIFT:         handle_ins_bias_drift,
}

# ── Tier 2: KB_ONLY — answered entirely from the knowledge base ───────────────
KB_DISPATCH: set[str] = {
    INTENT_FIRMWARE_ISSUES,
}

# ── Tier 3: LOG_THEN_KB — log facts extracted first, then KB augmented ─────────
LOG_THEN_KB_DISPATCH: set[str] = {
    INTENT_ANTENNA_CONFIG,
    INTENT_DIFF_APPLIED,
    INTENT_DIFF_REJECTED,
    INTENT_CORRECTION_LATENCY,
    INTENT_MEASUREMENT_HEALTH,
    INTENT_PARITY_ERRORS,
    INTENT_INS_PROFILE_SUITABILITY,
    INTENT_DMI_UPDATES,
    INTENT_ALIGN_UPDATES,
}

# ── LOG_THEN_KB handler map (same signature as HANDLER_DISPATCH) ──────────────
LOG_THEN_KB_HANDLERS: dict = {
    INTENT_ANTENNA_CONFIG:          handle_antenna_config,
    INTENT_DIFF_APPLIED:            handle_diff_applied,
    INTENT_DIFF_REJECTED:           handle_diff_rejected,
    INTENT_CORRECTION_LATENCY:      handle_correction_latency,
    INTENT_MEASUREMENT_HEALTH:      handle_measurement_health,
    INTENT_PARITY_ERRORS:           handle_parity_errors,
    INTENT_INS_PROFILE_SUITABILITY: handle_ins_profile_suitability,
    INTENT_DMI_UPDATES:             handle_dmi_updates,
    INTENT_ALIGN_UPDATES:           handle_align_updates,
}