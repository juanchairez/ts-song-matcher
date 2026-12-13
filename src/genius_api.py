import os
import re
import json
import time
from pathlib import Path
import pandas as pd
import lyricsgenius
from dotenv import load_dotenv

# Carga variables desde .env en la raíz del proyecto
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

DISCOGRAPHY_CATALOG = [
    {
        "era_id": 1,
        "era_name": "Taylor Swift",
        "year": 2006,
        "hex_color": "#2E8B57",
        "genius_album": "Taylor Swift (Deluxe)",
        "extra_tracks": []
    },
    {
        "era_id": 2,
        "era_name": "Fearless (Taylor's Version)",
        "year": 2021,
        "hex_color": "#D4AF37",
        "genius_album": "Fearless (Taylor's Version)",
        "extra_tracks": ["If This Was A Movie (Taylor's Version)"]
    },
    {
        "era_id": 3,
        "era_name": "Speak Now (Taylor's Version)",
        "year": 2023,
        "hex_color": "#6A0DAD",
        "genius_album": "Speak Now (Taylor's Version)",
        "extra_tracks": []
    },
    {
        "era_id": 4,
        "era_name": "Red (Taylor's Version)",
        "year": 2021,
        "hex_color": "#8B0000",
        "genius_album": "Red (Taylor's Version)",
        "extra_tracks": ["Safe & Sound (Taylor's Version)", "Eyes Open (Taylor's Version)"]
    },
    {
        "era_id": 5,
        "era_name": "1989 (Taylor's Version)",
        "year": 2023,
        "hex_color": "#6BA5D7",
        "genius_album": "1989 (Taylor's Version) [Deluxe]",
        "extra_tracks": ["Sweeter Than Fiction (Taylor's Version)"]
    },
    {
        "era_id": 6,
        "era_name": "reputation",
        "year": 2017,
        "hex_color": "#1C1C1C",
        "genius_album": "reputation",
        "extra_tracks": []
    },
    {
        "era_id": 7,
        "era_name": "Lover",
        "year": 2019,
        "hex_color": "#E88D9E",
        "genius_album": "Lover",
        "extra_tracks": ["All Of The Girls You Loved Before"]
    },
    {
        "era_id": 8,
        "era_name": "folklore",
        "year": 2020,
        "hex_color": "#7A7D7D",
        "genius_album": "folklore (deluxe version)",
        "extra_tracks": []
    },
    {
        "era_id": 9,
        "era_name": "evermore",
        "year": 2020,
        "hex_color": "#6B4423",
        "genius_album": "evermore (deluxe version)",
        "extra_tracks": []
    },
    {
        "era_id": 10,
        "era_name": "Midnights",
        "year": 2022,
        "hex_color": "#243447",
        "genius_album": "Midnights (The Til Dawn Edition)",
        "extra_tracks": ["You're Losing Me (From The Vault)"]
    },
    {
        "era_id": 11,
        "era_name": "The Tortured Poets Department",
        "year": 2024,
        "hex_color": "#5C5852",
        "genius_album": "THE TORTURED POETS DEPARTMENT: THE ANTHOLOGY",
        "extra_tracks": []
    },
    {
        "era_id": 12,
        "era_name": "The Life of a Showgirl",
        "year": 2025,
        "hex_color": "#E06D3B",
        "genius_album": "The Life of a Showgirl: The Encore",
        "extra_tracks": []
    }
]


def clean_lyrics_text(raw_text: str) -> str:
    """Elimina encabezados residuales y el contador final 'Embed' de Genius."""
    if not raw_text:
        return ""
    text = re.sub(r"^.*?Lyrics", "", raw_text, count=1, flags=re.DOTALL)
    text = re.sub(r"\d*Embed$", "", text.strip())
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_title_key(title: str) -> str:
    """Genera una llave canónica para deduplicar versiones y featurings."""
    t = title.lower().replace("’", "'")
    # Quita sufijos entre paréntesis o corchetes excepto (10 minute version)
    t = re.sub(r"\((?!10 minute version).*?\)", "", t)
    t = re.sub(r"\[.*?\]", "", t)
    t = re.sub(r"[^a-z0-9\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()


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


def fetch_and_cache_eras(genius: lyricsgenius.Genius) -> list[dict]:
    all_records = []

    for era in DISCOGRAPHY_CATALOG:
        cache_file = RAW_DIR / f"era_{era['era_id']:02d}.json"

        # Si ya existe respaldo en data/raw/, lo reutiliza sin gastar peticiones
        if cache_file.exists():
            print(f"[CACHE] Cargando Era {era['era_id']}: {era['era_name']}")
            with open(cache_file, "r", encoding="utf-8") as f:
                all_records.extend(json.load(f))
            continue

        print(f"[API] Descargando Era {era['era_id']}: {era['genius_album']}...")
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
                    "lyrics": clean_lyrics_text(song.lyrics)
                })

        # Descarga pistas extra de la misma era (ej. You're Losing Me)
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
                    "lyrics": clean_lyrics_text(song.lyrics)
                })
            time.sleep(0.8)

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(era_records, f, ensure_ascii=False, indent=2)

        all_records.extend(era_records)
        print(f"   -> Guardadas {len(era_records)} pistas en {cache_file.name}")

    return all_records


def build_standardized_dataset(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    df["title_key"] = df["title"].apply(normalize_title_key)

    # Mantiene la primera aparición (versión principal) y descarta duplicados
    # Ej: conserva 'Karma' y descarta 'Karma (feat. Ice Spice)'
    df = df.drop_duplicates(subset=["era_id", "title_key"], keep="first").copy()

    # Filtra entradas vacías o instrumentales/intro sin letra
    df = df[df["lyrics"].str.len() > 50].reset_index(drop=True)
    df["song_id"] = df.index + 1

    cols = [
        "song_id", "era_id", "era_name", "album_edition",
        "year", "hex_color", "track_number", "title", "genius_url", "lyrics"
    ]
    return df[cols]


if __name__ == "__main__":
    genius_client = init_genius()
    raw_records = fetch_and_cache_eras(genius_client)
    df_clean = build_standardized_dataset(raw_records)

    output_csv = PROCESSED_DIR / "discography_standardized.csv"
    df_clean.to_csv(output_csv, index=False, encoding="utf-8")
    print(f"\nListo: {len(df_clean)} canciones únicas estandarizadas en {output_csv}")