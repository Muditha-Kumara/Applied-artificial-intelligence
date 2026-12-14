from __future__ import annotations

import gzip
import io
import json
import textwrap
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "individual_outputs"
POPULATION_URL = (
    "https://www.hel.fi/hel2/tietokeskus/data/helsinki/"
    "Vaestoennusteet/PKS_vaestoennuste_2018_2030.csv"
)
CHARGING_URL = "https://afir.digitraffic.fi/api/charging-network/v1/locations/all"
AREA_NAMES = {
    "Eteläinen suurpiiri": "Southern",
    "Läntinen suurpiiri": "Western",
    "Keskinen suurpiiri": "Central",
    "Pohjoinen suurpiiri": "Northern",
    "Koillinen suurpiiri": "Northeastern",
    "Kaakkoinen suurpiiri": "Southeastern",
    "Itäinen suurpiiri": "Eastern",
    "Östersundomin suurpiiri": "Östersundom",
}


def fetch(url: str) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "IndividualDatasetEvaluation/1.0",
            "Accept-Encoding": "identity",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        payload = response.read()
    return gzip.decompress(payload) if payload.startswith(b"\x1f\x8b") else payload


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    output_lines: list[str] = []

    def emit(message: str) -> None:
        print(message)
        output_lines.append(message)

    population = pd.read_csv(
        io.BytesIO(fetch(POPULATION_URL)),
        sep=";",
        encoding="latin-1",
        dtype={"Aluetaso/Regional Level": "string"},
    )
    year_columns = [str(year) for year in range(2018, 2031)]
    population_years = population[year_columns].apply(
        lambda column: pd.to_numeric(column, errors="coerce")
    )
    population[year_columns] = population_years
    population_missing = int(population[year_columns].isna().sum().sum())
    population_duplicates = int(population.duplicated().sum())

    city = population["Kunta/City"].astype(str).str.strip()
    area_level = population["Aluetaso/Regional Level"].astype(str).str.strip()
    age_group = population["Ikä/Age"].astype(str).str.strip()
    district_mask = city.eq("091 Helsinki") & area_level.eq("1")
    district_mask &= age_group.str.startswith("Yhteensä")
    districts = population.loc[
        district_mask,
        ["Alue/District", "2018", "2030"],
    ].copy()
    districts["Area"] = districts["Alue/District"].map(
        lambda value: AREA_NAMES.get(str(value).split(maxsplit=2)[-1], str(value))
    )
    districts["Change"] = districts["2030"] - districts["2018"]
    districts["Change (%)"] = districts["Change"] / districts["2018"] * 100
    districts = districts.sort_values("2030", ascending=False)
    districts.to_csv(OUTPUT_DIR / "population_by_major_district.csv", index=False)

    charging_data = json.loads(fetch(CHARGING_URL))
    all_features = charging_data["features"]
    all_ids = [
        feature.get("properties", {}).get("id")
        for feature in all_features
        if feature.get("properties", {}).get("id")
    ]
    all_duplicate_rows = len(all_ids) - len(set(all_ids))

    helsinki_features = [
        feature
        for feature in all_features
        if (
            (feature.get("properties", {}).get("address") or {})
            .get("city", "")
            .strip()
            .casefold()
            == "helsinki"
        )
    ]
    raw_helsinki_ids = [
        feature.get("properties", {}).get("id")
        for feature in helsinki_features
        if feature.get("properties", {}).get("id")
    ]
    helsinki_duplicate_rows = len(raw_helsinki_ids) - len(set(raw_helsinki_ids))

    station_rows = []
    for feature in helsinki_features:
        properties = feature.get("properties", {})
        address = properties.get("address") or {}
        evses = properties.get("evses") or []
        station_rows.append(
            {
                "station_id": properties.get("id"),
                "station_name": properties.get("name"),
                "postal_code": address.get("postalCode"),
                "operator": (properties.get("operator") or {})
                .get("details", {})
                .get("name", "Unknown"),
                "modified_at": properties.get("modifiedAt"),
                "evse_count": len(evses),
                "connector_count": sum(
                    len(evse.get("connectors") or []) for evse in evses
                ),
                "has_coordinates": bool(
                    feature.get("geometry", {}).get("coordinates")
                ),
            }
        )
    stations = pd.DataFrame(station_rows)
    if stations["station_id"].isna().any():
        raise ValueError("Charging registry contains a Helsinki record without an ID.")
    stations["modified_at"] = pd.to_datetime(
        stations["modified_at"], errors="coerce", utc=True
    )
    stations = (
        stations.sort_values("modified_at")
        .drop_duplicates(subset="station_id", keep="last")
        .copy()
    )
    missing_names = int(stations["station_name"].isna().sum())
    missing_postal_codes = int(stations["postal_code"].isna().sum())
    missing_coordinates = int((~stations["has_coordinates"]).sum())
    stations.to_csv(OUTPUT_DIR / "helsinki_charging_locations.csv", index=False)

    emit("HELSINKI EV CHARGING DEMAND: DATA EXPLORATION")
    emit(f"Population CSV: {len(population):,} rows x {len(population.columns)} columns")
    emit(
        "Population source: "
        f"{population_missing:,} missing/suppressed cells in 2018-2030; "
        f"{population_duplicates:,} exact duplicate rows."
    )
    emit(
        f"Helsinki major-area totals: {len(districts)} areas; "
        f"{int(districts[['2018', '2030']].isna().sum().sum())} missing values "
        "in selected 2018/2030 figures."
    )
    emit(
        "Highest projected populations in 2030: "
        + "; ".join(
            f"{row['Area']} {int(row['2030']):,}"
            for _, row in districts.head(5).iterrows()
        )
    )
    biggest_growth = districts.sort_values("Change", ascending=False).iloc[0]
    fastest_growth = districts.sort_values("Change (%)", ascending=False).iloc[0]
    emit(
        f"Largest numeric increase: {biggest_growth['Area']} "
        f"+{int(biggest_growth['Change']):,} ({biggest_growth['Change (%)']:.1f}%)."
    )
    emit(
        f"Fastest percentage increase: {fastest_growth['Area']} "
        f"{fastest_growth['Change (%)']:.1f}% "
        f"({int(fastest_growth['2018']):,} to {int(fastest_growth['2030']):,})."
    )
    emit(
        f"Charging registry snapshot: {charging_data.get('modifiedAt', 'not supplied')}."
    )
    emit(
        f"Registry locations: {len(all_features):,} Finland-wide, "
        f"{all_duplicate_rows:,} repeated ID rows Finland-wide."
    )
    emit(
        f"Helsinki records: {len(helsinki_features):,} raw; "
        f"{helsinki_duplicate_rows:,} repeated ID row(s); "
        f"{len(stations):,} unique locations after deduplication."
    )
    emit(
        "Unique Helsinki records missing name/postal code/coordinates: "
        f"{missing_names}/{missing_postal_codes}/{missing_coordinates}."
    )
    emit(
        "Connector records in deduplicated Helsinki locations: "
        f"{int(stations['connector_count'].sum()):,}."
    )
    emit(
        "Label check: neither source contains observed district-level charging demand; "
        "no supervised prediction model was trained."
    )

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    plot_data = districts.sort_values("2030", ascending=True)
    axes[0].barh(plot_data["Area"], plot_data["2030"], color="#176b87")
    axes[0].set_title("Population projection by major area (2030)")
    axes[0].set_xlabel("Residents (projected)")
    axes[0].grid(axis="x", alpha=0.25)
    axes[1].barh(plot_data["Area"], plot_data["Change (%)"], color="#e08e45")
    axes[1].set_title("Projected population change (2018-2030)")
    axes[1].set_xlabel("Change (%)")
    axes[1].grid(axis="x", alpha=0.25)
    figure.suptitle("Helsinki: population context for EV infrastructure planning")
    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "population_exploration.png", dpi=180, bbox_inches="tight"
    )
    plt.close(figure)

    postal_counts = (
        stations["postal_code"]
        .fillna("Unknown")
        .value_counts()
        .head(10)
        .sort_values()
    )
    figure, axis = plt.subplots(figsize=(8, 5.5))
    axis.barh(postal_counts.index.astype(str), postal_counts.values, color="#438a5e")
    axis.set_title("Unique Helsinki charging locations by postal code")
    axis.set_xlabel("Locations (registry snapshot)")
    axis.set_ylabel("Postal code")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        OUTPUT_DIR / "charging_locations_by_postal_code.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(figure)

    (OUTPUT_DIR / "analysis_output.txt").write_text(
        "\n".join(output_lines) + "\n", encoding="utf-8"
    )
    screenshot, axis = plt.subplots(figsize=(12, 6.2))
    screenshot.patch.set_facecolor("#17212b")
    axis.set_facecolor("#17212b")
    axis.axis("off")
    console_text = "\n".join(
        textwrap.fill(line, width=108, subsequent_indent="    ")
        for line in output_lines
    )
    axis.text(
        0.035,
        0.95,
        "$ python 1.2/analyze_ev_demand.py\n\n" + console_text,
        va="top",
        ha="left",
        color="#e6edf3",
        family="monospace",
        fontsize=10,
        linespacing=1.5,
    )
    screenshot.savefig(
        OUTPUT_DIR / "console_output.png",
        dpi=180,
        facecolor=screenshot.get_facecolor(),
        bbox_inches="tight",
    )
    plt.close(screenshot)


if __name__ == "__main__":
    main()
