import re
import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Patrones generales de pistas habladas, prólogos o material editorial
NON_SONG_PATTERNS = re.compile(
    r"(\bprologue\b|\bepilogue\b|\bforeword\b|\bliner notes\b|\bpoem\b|"
    r"\bbooklet\b|\bcover art\b|\btracklist\b|\bin summation\b|\bcredits\b|"
    r"\bvoice memo\b|\bphone call\b|\binterview\b|\bspeech\b|\bskit\b|\bintro\b)",
    flags=re.IGNORECASE
)

# Lista explícita de llaves normalizadas para casos puntuales
EXCLUDED_TITLE_KEYS = {
    "taylors phone call with tim mcgraw",
    "phone call with tim mcgraw",
}


def normalize_title_key(title: str) -> str:
    """Genera una llave canónica para deduplicar remixes y featurings."""
    t = title.lower().replace("’", "'")
    t = re.sub(r"\((?!10 minute version).*?\)", "", t)
    t = re.sub(r"\[.*?\]", "", t)
    t = re.sub(r"[^a-z0-9\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def clean_lyrics(text: str) -> str:
    """Normaliza saltos de línea y elimina residuos de la API de Genius."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"^.*?Lyrics", "", text, count=1, flags=re.DOTALL)
    text = re.sub(r"\d*Embed$", "", text.strip())
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def run_cleaning_pipeline() -> pd.DataFrame:
    json_files = sorted(RAW_DIR.glob("era_*.json"))
    if not json_files:
        raise FileNotFoundError("No se encontraron archivos era_*.json en data/raw/")

    records = []
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            records.extend(json.load(f))

    df = pd.DataFrame(records)

    # 1. Descartar prólogos, llamadas, poemas y material editorial
    df = df[~df["title"].str.contains(NON_SONG_PATTERNS, na=False)].copy()

    # 2. Limpiar texto y filtrar pistas sin letra suficiente
    df["lyrics"] = df["lyrics"].apply(clean_lyrics)
    df = df[df["lyrics"].str.len() > 80].copy()

    # 3. Normalizar llaves, excluir casos puntuales y deduplicar por Era
    df["title_key"] = df["title"].apply(normalize_title_key)
    df = df[~df["title_key"].isin(EXCLUDED_TITLE_KEYS)].copy()
    df = df.drop_duplicates(subset=["era_id", "title_key"], keep="first").reset_index(drop=True)

    # 4. Estandarizar IDs
    df["song_id"] = df.index + 1

    cols = [
        "song_id", "era_id", "era_name", "year", "hex_color",
        "track_number", "title", "genius_url", "lyrics"
    ]
    return df[cols]


if __name__ == "__main__":
    df_clean = run_cleaning_pipeline()
    output_path = PROCESSED_DIR / "discography_clean.csv"
    df_clean.to_csv(output_path, index=False, encoding="utf-8")

    print("--- Auditoría de canciones limpias por Era ---")
    print(df_clean.groupby(["era_id", "era_name"])["song_id"].count().to_string())
    print(f"\nDataset limpio guardado en: {output_path} ({len(df_clean)} canciones)")