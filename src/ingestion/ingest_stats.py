import nfl_data_py as nfl
import sqlite3
from pathlib import Path


DB_PATH = Path("data/nfl_stats.db")


def build_nfl_database(year=2024):
    print(f"🏈 Fetching {year} Play-by-Play data...")
    cols = [
        "play_id",
        "game_id",
        "week",
        "posteam",
        "defteam",
        "side_of_field",
        "yardline_100",
        "down",
        "ydstogo",
        "play_type",
        "yards_gained",
        "pass_length",
        "air_yards",
        "epa",
        "wpa",
        "success",
        "passer_player_name",
        "receiver_player_name",
        "rusher_player_name",
    ]

    df = nfl.import_pbp_data([year], columns=cols)
    df = df.dropna(subset=["posteam", "epa"])
    df["week"] = df["week"].astype(int)
    df["play_type"] = df["play_type"].fillna("other")

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    df.to_sql("pbp_2024", conn, if_exists="replace", index=False)

    cursor = conn.cursor()
    cursor.execute("CREATE INDEX idx_passer ON pbp_2024 (passer_player_name)")
    cursor.execute("CREATE INDEX idx_rusher ON pbp_2024 (rusher_player_name)")

    conn.close()

    print(f"Database built at {DB_PATH}")


if __name__ == "__main__":
    build_nfl_database()
