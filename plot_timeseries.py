"""
Raw timeseries plots of important variables from each data file.
Date range: 26 Feb 2026 – 11 Mar 2026
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ── Output directory ────────────────────────────────────────────────────────────
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Date-range filter ───────────────────────────────────────────────────────────
START = pd.Timestamp("2026-02-26")
END   = pd.Timestamp("2026-03-12")          # exclusive upper bound (covers full 11 Mar)

DATE_FMT = mdates.DateFormatter("%d %b")    # axis label format


def _save(fig: plt.Figure, name: str) -> str:
    path = os.path.join(PLOTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")
    return path


def _apply_date_axis(axes):
    """Format x-axis ticks on every Axes object in *axes*."""
    for ax in (axes if hasattr(axes, "__iter__") else [axes]):
        ax.xaxis.set_major_formatter(DATE_FMT)
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")


# ════════════════════════════════════════════════════════════════════════════════
# 1.  Reference instrument  –  AirQualityDataHourly.csv
# ════════════════════════════════════════════════════════════════════════════════
def plot_air_quality():
    print("Plotting AirQualityDataHourly …")

    df = pd.read_csv(
        "AirQualityDataHourly.csv",
        skiprows=11,          # skip site-metadata header block
        header=0,
        usecols=[0, 1, 2, 4, 6, 8, 10],
        names=["Date", "Time", "PM10", "PM2.5", "WindDir", "WindSpeed", "Temp"],
    )

    # Build datetime index
    # The file uses "24:00:00" for midnight; replace before parsing
    df["Time"] = df["Time"].str.replace("24:00:00", "00:00:00")
    df["datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str),
        errors="coerce",
    )
    # Rows that originally had "24:00:00" belong to the *next* day
    mask_midnight = df["Time"] == "00:00:00"
    df.loc[mask_midnight, "datetime"] += pd.Timedelta(days=1)

    # Convert measurement columns to numeric
    for col in ["PM10", "PM2.5", "WindDir", "WindSpeed", "Temp"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[(df["datetime"] >= START) & (df["datetime"] < END)].copy()

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)
    fig.suptitle(
        "Reference Instrument – Leicester University\n(AirQualityDataHourly)",
        fontsize=13, fontweight="bold",
    )

    axes[0].plot(df["datetime"], df["PM10"], color="steelblue", linewidth=0.9)
    axes[0].set_ylabel("PM₁₀\n(µg m⁻³)")
    axes[0].set_title("PM₁₀ particulate matter")

    axes[1].plot(df["datetime"], df["PM2.5"], color="darkorange", linewidth=0.9)
    axes[1].set_ylabel("PM₂.₅\n(µg m⁻³)")
    axes[1].set_title("PM₂.₅ particulate matter")

    axes[2].plot(df["datetime"], df["WindDir"], color="purple", linewidth=0.6, marker=".", markersize=2)
    axes[2].set_ylabel("Wind dir\n(°)")
    axes[2].set_title("Modelled Wind Direction")

    axes[3].plot(df["datetime"], df["WindSpeed"], color="seagreen", linewidth=0.9)
    axes[3].set_ylabel("Wind speed\n(m s⁻¹)")
    axes[3].set_title("Modelled Wind Speed")

    axes[4].plot(df["datetime"], df["Temp"], color="crimson", linewidth=0.9)
    axes[4].set_ylabel("Temperature\n(°C)")
    axes[4].set_title("Modelled Temperature")

    _apply_date_axis(axes)
    axes[-1].set_xlabel("Date (2026)")

    for ax in axes:
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.tight_layout()
    _save(fig, "01_air_quality_reference.png")


# ════════════════════════════════════════════════════════════════════════════════
# 2.  Low-cost sensor  –  LCS_data_120326_with_recovered_timestamps.csv
# ════════════════════════════════════════════════════════════════════════════════
def plot_lcs():
    print("Plotting LCS data …")

    df = pd.read_csv("LCS_data_120326_with_recovered_timestamps.csv")
    df["datetime"] = pd.to_datetime(df["Date_recovered"], errors="coerce")

    for col in ["PM1.0_AE", "PM2.5_AE", "PM10.0_AE", "Temp_C", "RH_pct", "Pressure_hPa"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[(df["datetime"] >= START) & (df["datetime"] < END)].copy()

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(6, 1, figsize=(12, 16), sharex=True)
    fig.suptitle(
        "Low-Cost Sensor (LCS)\n(LCS_data_120326_with_recovered_timestamps)",
        fontsize=13, fontweight="bold",
    )

    panels = [
        ("PM1.0_AE",       "PM₁.₀ AE\n(µg m⁻³)",   "steelblue",  "PM₁.₀ (Ambient Equivalent)"),
        ("PM2.5_AE",       "PM₂.₅ AE\n(µg m⁻³)",   "darkorange", "PM₂.₅ (Ambient Equivalent)"),
        ("PM10.0_AE",      "PM₁₀ AE\n(µg m⁻³)",    "forestgreen","PM₁₀ (Ambient Equivalent)"),
        ("Temp_C",         "Temperature\n(°C)",      "crimson",    "Temperature"),
        ("RH_pct",         "Relative Humidity\n(%)", "royalblue",  "Relative Humidity"),
        ("Pressure_hPa",   "Pressure\n(hPa)",        "saddlebrown","Atmospheric Pressure"),
    ]

    for ax, (col, ylabel, color, title) in zip(axes, panels):
        ax.plot(df["datetime"], df[col], color=color, linewidth=0.5, alpha=0.8)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.5)

    _apply_date_axis(axes)
    axes[-1].set_xlabel("Date (2026)")

    fig.tight_layout()
    _save(fig, "02_lcs_sensor.png")


# ════════════════════════════════════════════════════════════════════════════════
# 3.  Gravimetric filter measurements  –  leckel_filter_meas.csv
# ════════════════════════════════════════════════════════════════════════════════
def plot_filter():
    print("Plotting filter measurements …")

    df = pd.read_csv("leckel_filter_meas.csv")
    df["start_time"] = pd.to_datetime(df["start_time"], dayfirst=True, errors="coerce")
    df["end_time"]   = pd.to_datetime(df["end_time"],   dayfirst=True, errors="coerce")
    df["avg_ug_m3"]  = pd.to_numeric(df["avg_ug_m3"],  errors="coerce")
    df["operating_m3"] = pd.to_numeric(df["operating_m3"], errors="coerce")

    df = df[(df["start_time"] >= START) & (df["start_time"] < END)].copy()

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.suptitle(
        "Leckel Gravimetric Filter Measurements\n(leckel_filter_meas)",
        fontsize=13, fontweight="bold",
    )

    # Bar chart centred on each sample mid-point
    mid = df["start_time"] + (df["end_time"] - df["start_time"]) / 2

    axes[0].bar(mid, df["avg_ug_m3"], width=0.7, color="darkorange", alpha=0.8, edgecolor="k")
    axes[0].set_ylabel("Mass concentration\n(µg m⁻³)")
    axes[0].set_title("Daily average PM₂.₅ mass concentration")
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.5)

    axes[1].bar(mid, df["operating_m3"], width=0.7, color="steelblue", alpha=0.8, edgecolor="k")
    axes[1].set_ylabel("Volume sampled\n(m³)")
    axes[1].set_title("Volume of air sampled per filter period")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)

    _apply_date_axis(axes)
    axes[-1].set_xlabel("Date (2026)")

    fig.tight_layout()
    _save(fig, "03_filter_measurements.png")


# ════════════════════════════════════════════════════════════════════════════════
# 4.  Met station  –  met_data_120326.csv
# ════════════════════════════════════════════════════════════════════════════════
def plot_met():
    print("Plotting met station data …")

    col_names = [
        "TIMESTAMP", "RECORD", "BattV_Avg", "PTemp_C_Avg",
        "AirTC_Avg", "RH", "SlrW_Avg", "SlrMJ_Tot",
        "WS_ms_S_WVT", "WindDir_D1_WVT", "Rain_mm_Tot", "BP_mbar_Avg",
    ]
    df = pd.read_csv(
        "met_data_120326.csv",
        skiprows=4,
        header=None,
        names=col_names,
    )
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"], format="%m/%d/%Y %H:%M", errors="coerce")

    for col in col_names[2:]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[(df["TIMESTAMP"] >= START) & (df["TIMESTAMP"] < END)].copy()

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(7, 1, figsize=(12, 18), sharex=True)
    fig.suptitle(
        "Meteorological Station\n(met_data_120326)",
        fontsize=13, fontweight="bold",
    )

    panels = [
        ("AirTC_Avg",       "Air Temp\n(°C)",        "crimson",     "Air Temperature"),
        ("RH",              "RH\n(%)",               "royalblue",   "Relative Humidity"),
        ("SlrW_Avg",        "Solar Rad.\n(W m⁻²)",  "goldenrod",   "Solar Radiation"),
        ("WS_ms_S_WVT",     "Wind speed\n(m s⁻¹)",  "seagreen",    "Wind Speed"),
        ("WindDir_D1_WVT",  "Wind dir\n(°)",         "purple",      "Wind Direction"),
        ("Rain_mm_Tot",     "Rainfall\n(mm)",        "steelblue",   "Rainfall (10-min total)"),
        ("BP_mbar_Avg",     "Pressure\n(mbar)",      "saddlebrown", "Barometric Pressure"),
    ]

    for ax, (col, ylabel, color, title) in zip(axes, panels):
        ax.plot(df["TIMESTAMP"], df[col], color=color, linewidth=0.7)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.5)

    _apply_date_axis(axes)
    axes[-1].set_xlabel("Date (2026)")

    fig.tight_layout()
    _save(fig, "04_met_station.png")


# ════════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # Run from the repository root so relative CSV paths work
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    plot_air_quality()
    plot_lcs()
    plot_filter()
    plot_met()

    print("\nAll plots saved to:", PLOTS_DIR)
