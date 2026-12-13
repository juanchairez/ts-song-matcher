import os
import re
import json
import time
import lyricsgenius
from dotenv import load_dotenv
from src.config import BASE_DIR, RAW_DIR, DISCOGRAPHY_CATALOG

load_dotenv(BASE_DIR / ".env")


def _strip_genius_noise(raw_text: str) -> str:
    if not raw_text:
        return ""
    text = re.sub(r"^.*?Lyrics", "", raw_text, count=1, flags=re.DOTALL)
    text = re.sub(r"\d*Embed$", "", text.strip())
    return text.strip()


def init_genius() -> lyricsgenius.Genius:
    token = os.getenv("GENIUS_ACCESS_TOKEN")
    if not token:
        raise ValueError("Falta GENIUS_ACCESS_TOKEN en el archivo .env")

    genius = lyricsgenius.Genius(
        token,
        timeout=20,
        sleep_time=0.8,
        retries=3,
        remove_section_headers=True
    )
    genius.excluded_terms = ["(Remix)", "(Live)", "(Demo)", "(Voice Memo)", "(Acoustic)"]
    return genius


def run_ingestion(force_refresh: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    genius = None

    for era in DISCOGRAPHY_CATALOG:
        cache_file = RAW_DIR / f"era_{era['era_id']:02d}.json"
        if cache_file.exists() and not force_refresh:
            print(f"[CACHE] Era {era['era_id']:02d} ({era['era_name']}) ya descargada.")
            continue

        if genius is None:
            genius = init_genius()

        print(f"[API] Descargando Era {era['era_id']:02d}: {era['genius_album']}...")
        era_records = []

        album = genius.search_album(era["genius_album"], "Taylor Swift")
        if album:
            for idx, track in enumerate(album.tracks, start=1):
                song = track[1] if isinstance(track, tuple) else track.song
                era_records.append({
                    "era_id": era["era_id"],
                    "era_name": era["era_name"],
                    "album_edition": album.name,
                    "year": era["year"],
                    "hex_color": era["hex_color"],
                    "track_number": idx,
                    "title": song.title.strip(),
                    "genius_url": song.url,
                    "lyrics": _strip_genius_noise(song.lyrics)
                })

        for extra_title in era["extra_tracks"]:
            song = genius.search_song(extra_title, "Taylor Swift")
            if song:
                era_records.append({
                    "era_id": era["era_id"],
                    "era_name": era["era_name"],
                    "album_edition": "Vault / Bonus Single",
                    "year": era["year"],
                    "hex_color": era["hex_color"],
                    "track_number": len(era_records) + 1,
                    "title": song.title.strip(),
                    "genius_url": song.url,
                    "lyrics": _strip_genius_noise(song.lyrics)
                })
            time.sleep(0.8)

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(era_records, f, ensure_ascii=False, indent=2)
        print(f"   -> Guardadas {len(era_records)} pistas en {cache_file.name}")


if __name__ == "__main__":
    run_ingestion()