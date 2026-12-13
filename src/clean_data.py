import re
import json
import pandas as pd
from src.config import RAW_DIR, PROCESSED_DIR, NON_SONG_PATTERNS, EXCLUDED_TITLE_KEYS


def format_display_title(title: str) -> str:
    """Elimina '(Taylor's Version)' y '[Taylor's Version]' para una tarjeta limpia."""
    cleaned = re.sub(
        r"\s*[\(\[]taylor['’´]?s\s+version[\)\]]",
        "",
        title,
        flags=re.IGNORECASE
    )
    return cleaned.strip()


def normalize_title_key(title: str) -> str:
    """Genera una llave canónica para deduplicar versiones y featurings."""
    t = title.lower().replace("’", "'")
    t = re.sub(r"\((?!10 minute version).*?\)", "", t)
    t = re.sub(r"\[.*?\]", "", t)
    t = re.sub(r"[^a-z0-9\s]", "", t)
    return re.sub(r"\s+", " ", t).strip()


def clean_lyrics(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"^.*?Lyrics", "", text, count=1, flags=re.DOTALL)
    text = re.sub(r"\d*Embed$", "", text.strip())
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def run_cleaning() -> pd.DataFrame:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    json_files = sorted(RAW_DIR.glob("era_*.json"))
    if not json_files:
        raise FileNotFoundError("No hay archivos era_*.json en data/raw/. Ejecuta genius_api.py primero.")

    records = []
    for jf in json_files:
        with open(jf, "r", encoding="utf-8") as f:
            records.extend(json.load(f))

    df = pd.DataFrame(records)

    # 1. Filtrar prólogos, llamadas y pistas habladas
    df = df[~df["title"].str.contains(NON_SONG_PATTERNS, na=False)].copy()

    # 2. Limpiar letras y descartar pistas sin contenido o escritas en prosa (notas/cartas)
    df["lyrics"] = df["lyrics"].apply(clean_lyrics)
    df = df[df["lyrics"].str.len() > 80].copy()

    def is_verse_structure(text: str) -> bool:
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if len(lines) < 6:
            return False
        avg_line_len = sum(len(l) for l in lines) / len(lines)
        return avg_line_len < 95

    df = df[df["lyrics"].apply(is_verse_structure)].copy()

    # 3. Normalizar llave, excluir casos puntuales y deduplicar por Era
    df["title_key"] = df["title"].apply(normalize_title_key)
    df = df[~df["title_key"].isin(EXCLUDED_TITLE_KEYS)].copy()
    df = df.drop_duplicates(subset=["era_id", "title_key"], keep="first").reset_index(drop=True)

    # 4. Estandarizar título visual e IDs
    df["title"] = df["title"].apply(format_display_title)
    df["song_id"] = df.index + 1

    cols = [
        "song_id", "era_id", "era_name", "year", "hex_color",
        "track_number", "title", "genius_url", "lyrics"
    ]
    df_clean = df[cols]

    output_path = PROCESSED_DIR / "discography_clean.csv"
    df_clean.to_csv(output_path, index=False, encoding="utf-8")

    print("\n--- Auditoría de canciones limpias por Era ---")
    print(df_clean.groupby(["era_id", "era_name"])["song_id"].count().to_string())
    print(f"\nGuardado: {output_path} ({len(df_clean)} canciones)")
    return df_clean


if __name__ == "__main__":
    run_cleaning()