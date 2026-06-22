import os
import time
import sqlite3
import pandas as pd
from tqdm import tqdm
from nba_api.stats.endpoints import leaguegamefinder, playbyplayv3

# Configuration
DB_DIR = "/home/nick/nba-transformer/data"
DB_PATH = os.path.join(DB_DIR, "nba_games.db")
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
            gamefinder = leaguegamefinder.LeagueGameFinder(
                season_nullable=season,
                league_id_nullable='00',
                season_type_nullable='Regular Season'
            )
            games_df = gamefinder.get_data_frames()[0]

            if 'GAME_ID' in games_df.columns:
                all_game_ids.update(games_df['GAME_ID'].unique())

            time.sleep(1.0)  # Gentle delay between index calls
        except Exception as e:
            print(f"  ❌ Error fetching index for season {season}: {e}")

    print(f"✅ Found {len(all_game_ids)} total unique historical games across specified seasons.")
    return sorted(list(all_game_ids))

def get_already_downloaded_games(conn):
    """Checks the local SQLite DB using V3 column parameters."""
    try:
        # V3 endpoints use camelCase 'gameId'
        df = pd.read_sql("SELECT DISTINCT gameId FROM play_by_play", conn)
        return set(df['gameId'].tolist())
    except Exception:
        # Fallback check just in case older legacy columns exist from prior runs
        try:
            df = pd.read_sql("SELECT DISTINCT GAME_ID FROM play_by_play", conn)
            return set(df['GAME_ID'].tolist())
        except Exception:
            return set()

def fetch_and_store_pbp():
    conn = setup_database()

    # 1. Fetch total target game IDs
    all_game_ids = get_unique_game_ids(SEASONS)

    # 2. Match against existing data
    existing_game_ids = get_already_downloaded_games(conn)
    games_to_download = [gid for gid in all_game_ids if gid not in existing_game_ids]

    print(f"📦 Local Database Status: {len(existing_game_ids)} games already downloaded.")
    print(f"⚡ Pipeline Schedule: {len(games_to_download)} remaining games to fetch.")

    if not games_to_download:
        print("🎉 Database is completely up to date!")
        conn.close()
        return

    # 3. Main tracking loop utilizing PlayByPlayV3
    for game_id in tqdm(games_to_download, desc="Downloading Play-by-Play"):
        retry_count = 0
        success = False

        while not success and retry_count < 3:
            try:
                # Upgraded to playbyplayv3
                pbp = playbyplayv3.PlayByPlayV3(game_id=game_id)
                pbp_df = pbp.get_data_frames()[0]

                if not pbp_df.empty:
                    pbp_df.to_sql('play_by_play', conn, if_exists='append', index=False)

                success = True
                time.sleep(0.8)  # Anti-throttling safety margin

            except Exception as e:
                retry_count += 1
                time.sleep(3.0 * retry_count)  # Exponential backoff delay

        if not success:
            print(f"\n❌ Failed to download game {game_id} after 3 attempts. Skipping to protect pipeline.")

    conn.close()
    print("\n🏁 Data pipeline step completed successfully!")

if __name__ == "__main__":
    fetch_and_store_pbp()
