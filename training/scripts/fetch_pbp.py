import os
import time
import sqlite3
import pandas as pd
from tqdm import tqdm
from nba_api.stats.endpoints import leaguegamefinder, playbyplayv2

# Configuration
DB_DIR = "../../../data"
DB_PATH = os.path.join(DB_DIR, "nba_games.db")
# Pulling the past 5 seasons up through the 2025-26 season
SEASONS = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]

def setup_database():
    """Creates the data directory and returns a connection to the SQLite DB."""
    os.makedirs(DB_DIR, exist_ok=True)
    return sqlite3.connect(DB_PATH)

def get_unique_game_ids(seasons):
    """Fetches all unique NBA regular season game IDs for designated seasons."""
    print("🤖 Step 1: Querying index of historical game IDs...")
    all_game_ids = set()

    for season in seasons:
        print(f"  -> Pulling game log index for season: {season}")
        try:
            # league_id_nullable='00' explicitly targets the NBA
            gamefinder = leaguegamefinder.LeagueGameFinder(
                season_nullable=season,
                league_id_nullable='00',
                season_type_nullable='Regular Season'
            )
            games_df = gamefinder.get_data_frames()[0]

            # LeagueGameFinder returns 2 rows per game (one for each team).
            # We extract unique GAME_ID values to avoid duplication.
            if 'GAME_ID' in games_df.columns:
                all_game_ids.update(games_df['GAME_ID'].unique())

            time.sleep(1.0)  # Gentle delay between index calls
        except Exception as e:
            print(f"  ❌ Error fetching index for season {season}: {e}")

    print(f"✅ Found {len(all_game_ids)} total unique historical games across specified seasons.")
    return sorted(list(all_game_ids))

def get_already_downloaded_games(conn):
    """Checks the local SQLite DB to see which games have already been processed."""
    try:
        df = pd.read_sql("SELECT DISTINCT GAME_ID FROM play_by_play", conn)
        return set(df['GAME_ID'].tolist())
    except Exception:
        # Returns an empty set if the 'play_by_play' table doesn't exist yet
        return set()

def fetch_and_store_pbp():
    conn = setup_database()

    # 1. Fetch total target game IDs from the NBA endpoints
    all_game_ids = get_unique_game_ids(SEASONS)

    # 2. Match against what we've already parsed locally
    existing_game_ids = get_already_downloaded_games(conn)
    games_to_download = [gid for gid in all_game_ids if gid not in existing_game_ids]

    print(f"📦 Local Database Status: {len(existing_game_ids)} games already downloaded.")
    print(f"⚡ Pipeline Schedule: {len(games_to_download)} remaining games to fetch.")

    if not games_to_download:
        print("🎉 Database is completely up to date!")
        conn.close()
        return

    # 3. Main tracking loop to pull PlayByPlayV2 data
    # tqdm provides a real-time terminal progress bar
    for game_id in tqdm(games_to_download, desc="Downloading Play-by-Play"):
        retry_count = 0
        success = False

        while not success and retry_count < 3:
            try:
                pbp = playbyplayv2.PlayByPlayV2(game_id=game_id)
                pbp_df = pbp.get_data_frames()[0]

                if not pbp_df.empty:
                    # Append dataframe records to our SQLite table
                    pbp_df.to_sql('play_by_play', conn, if_exists='append', index=False)

                success = True
                # CRUCIAL: The NBA API will aggressively drop connections or return 429s
                # if you do not pace requests. Keep this delay at ~0.8 to 1.0 seconds.
                time.sleep(0.8)

            except Exception as e:
                retry_count += 1
                print(f"\n⚠️ Connection issue on Game {game_id} (Attempt {retry_count}/3). Retrying...")
                time.sleep(3.0 * retry_count)  # Exponential backoff delay

        if not success:
            print(f"\n❌ Failed to download game {game_id} after 3 attempts. Skipping to protect pipeline.")

    conn.close()
    print("\n🏁 Data pipeline step completed successfully!")

if __name__ == "__main__":
    fetch_and_store_pbp()
