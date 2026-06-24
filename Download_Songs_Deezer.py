import os
import pandas as pd
import requests
from tqdm import tqdm
from pydub import AudioSegment
from urllib.parse import quote

# ============================================================
# CONFIG (FULL DOWNLOAD)
# ============================================================

CSV_FILE = "msd_ids_7digital.csv"

SAVE_MP3_DIR = "deezer_previews_mp3"
SAVE_WAV_DIR = "deezer_previews_wav"

os.makedirs(SAVE_MP3_DIR, exist_ok=True)
os.makedirs(SAVE_WAV_DIR, exist_ok=True)


# ============================================================
# SAFE DEEZER SEARCH FUNCTION (NEVER CRASHES)
# ============================================================

def search_deezer_track(title, artist):
    """Safe Deezer search — always returns (track_id, preview_url) or (None, None)."""

    try:
        if pd.isna(title):
            return None, None

        # Build query
        if not pd.isna(artist):
            query = quote(f'track:"{title}" artist:"{artist}"')
        else:
            query = quote(f'track:"{title}"')

        url = f"https://api.deezer.com/search?q={query}&limit=1"
        r = requests.get(url, timeout=10)

        if r.status_code != 200:
            return None, None

        results = r.json().get("data", [])
        if not results:
            return None, None

        track = results[0]
        return track["id"], track["preview"]

    except Exception:
        return None, None


# ============================================================
# LOAD FULL CSV DATA
# ============================================================

df = pd.read_csv(CSV_FILE)
df = df[['title', 'artist_name']].dropna(subset=['title'])   # Titles required

print(f"\n📀 Total tracks to process: {len(df)}\n")


# ============================================================
# MAIN SAFE DOWNLOAD LOOP (WILL NEVER CRASH)
# ============================================================

missing_preview = []
not_found = []
downloaded = []
errors = []

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Downloading Deezer previews", smoothing=0.1):

    title = row["title"]
    artist = row["artist_name"] if not pd.isna(row["artist_name"]) else None

    # 1. Safe search
    try:
        track_id, preview_url = search_deezer_track(title, artist)
    except Exception as e:
        errors.append((title, str(e)))
        continue

    # No match found
    if track_id is None:
        not_found.append(title)
        continue

    # Match found but no preview
    if preview_url is None:
        missing_preview.append(title)
        continue

    mp3_path = os.path.join(SAVE_MP3_DIR, f"{track_id}.mp3")
    wav_path = os.path.join(SAVE_WAV_DIR, f"{track_id}.wav")

    # Skip if previously downloaded (resume mode)
    if os.path.exists(wav_path):
        continue

    # 2. Download MP3 safely
    try:
        r = requests.get(preview_url, timeout=10)
        if r.status_code != 200:
            missing_preview.append(title)
            continue

        with open(mp3_path, "wb") as f:
            f.write(r.content)

    except Exception as e:
        errors.append((title, f"MP3 download error: {e}"))
        continue

    # 3. Convert to WAV safely
    try:
        AudioSegment.from_mp3(mp3_path).export(wav_path, format="wav")
        downloaded.append(title)

    except Exception as e:
        errors.append((title, f"WAV conversion error: {e}"))
        continue


# ============================================================
# SAVE LOG FILES (ALWAYS SAVED, EVEN IF ERRORS)
# ============================================================

pd.DataFrame({"title": downloaded}).to_csv("deezer_downloaded_full.csv", index=False)
pd.DataFrame({"title": not_found}).to_csv("deezer_not_found_full.csv", index=False)
pd.DataFrame({"title": missing_preview}).to_csv("deezer_missing_preview_full.csv", index=False)
pd.DataFrame(errors, columns=["title", "error"]).to_csv("deezer_errors_full.csv", index=False)

print("\n==============================================")
print("🎉 FULL DOWNLOAD COMPLETE (CRASH-PROOF MODE)!")
print(f"✔ Downloaded preview clips : {len(downloaded)}")
print(f"✔ No match found           : {len(not_found)}")
print(f"✔ No preview available     : {len(missing_preview)}")
print(f"✔ Unexpected errors        : {len(errors)}")
print("==============================================")
