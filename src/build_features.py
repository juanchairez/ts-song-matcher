import re
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

# Anclas semánticas para clasificar automáticamente cada canción en las 4 dimensiones del quiz
QUESTION_ANCHORS = {
    "vibe_rhythm": {
        "caotico": "chaotic fast anxious overwhelmed racing mind breathless drama",
        "nostalgico": "nostalgic slow sad memories melancholic longing past autumn rain",
        "enfoque": "focused determined revenge strategic sharp ambitious cold power",
        "ligero": "light happy carefree dancing fun joyful bright celebration"
    },
    "reaction_style": {
        "analizar": "overthinking analyzing every detail questioning why replay memories",
        "humor": "laughing it off sarcastic witty self-aware ironic shrug",
        "silencio": "quiet suffering keeping secrets alone late night crying silently",
        "revancha": "revenge standing up fighting back fearless ruthless unapologetic"
    },
    "aesthetic_scene": {
        "noche_auto": "driving at night highway headlights midnight city car windows down",
        "lluvia_cafe": "rainy afternoon quiet room coffee notebook cozy melancholy",
        "fiesta": "party dancing crowded room glitter champagne loud music",
        "ciudad_nueva": "new city walking alone independence fresh start freedom"
    },
    "message_intent": {
        "abrazo": "comforting warm understanding healing gentle empathy not alone",
        "verdad_incomoda": "harsh truth brutal honesty heartbreak reality check confession",
        "subir_animo": "empowering uplifting confidence victory energetic feel good"
    }
}


def extract_semantic_snippet(lyrics: str, title: str, model: SentenceTransformer) -> str:
    """
    Selecciona el par de versos consecutivos más representativo del significado
    global de la canción mediante similitud semántica (extractive summarization).
    """
    lines = [line.strip() for line in lyrics.splitlines() if line.strip()]

    # 1. Filtrar líneas válidas (longitud adecuada y sin vocalizaciones vacías)
    clean_lines = [
        line for line in lines
        if 20 <= len(line) <= 95
        and not re.match(r"^(oh|ah|yeah|la|na|ha|ooh|mmh|\W)+$", line, re.IGNORECASE)
    ]

    if len(clean_lines) < 2:
        return clean_lines[0] if clean_lines else lines[0][:120]

    # 2. Construir pares de versos consecutivos únicos (ventana deslizante)
    candidates = []
    seen = set()
    for i in range(len(clean_lines) - 1):
        pair = f"{clean_lines[i]} / {clean_lines[i + 1]}"
        norm_pair = re.sub(r"[^a-z0-9]", "", pair.lower())

        if clean_lines[i].lower() == clean_lines[i + 1].lower() or norm_pair in seen:
            continue

        # Verifica diversidad mínima de palabras (evita repeticiones de coro vacías)
        words = re.findall(r"\b[a-z']+\b", pair.lower())
        if len(words) >= 6 and (len(set(words)) / len(words)) >= 0.55:
            seen.add(norm_pair)
            candidates.append(pair)

    if not candidates:
        return f"{clean_lines[0]} / {clean_lines[1]}"

    # 3. Vectorizar toda la letra (significado global) y cada par candidato
    song_vector = model.encode(lyrics[:2000], normalize_embeddings=True)
    candidate_vectors = model.encode(candidates, normalize_embeddings=True)

    scores = np.matmul(candidate_vectors, song_vector)

    # 4. Penalización suave si solo repite el título de la canción
    clean_title = re.sub(r"\(.*?\)", "", title).strip().lower()
    for idx, cand in enumerate(candidates):
        if clean_title and clean_title in cand.lower():
            scores[idx] -= 0.08

    best_idx = int(np.argmax(scores))
    return candidates[best_idx]


def generate_features(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    print(f"Cargando modelo {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    texts = [
        f"Song: {row.title} ({row.era_name}). Lyrics: {row.lyrics[:1500]}"
        for row in df.itertuples()
    ]

    print(f"Vectorizando {len(df)} canciones...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    # Clasificación Zero-Shot por similitud del coseno (vectores ya normalizados)
    for dimension, options in QUESTION_ANCHORS.items():
        labels = list(options.keys())
        anchor_embs = model.encode(list(options.values()), normalize_embeddings=True)
        sims = np.matmul(embeddings, anchor_embs.T)
        df[dimension] = [labels[i] for i in np.argmax(sims, axis=1)]

    # Extracción del par de versos más significativo de cada canción
    print("Extrayendo el verso más significativo de cada canción...")
    df["lyric_snippet"] = [
        extract_semantic_snippet(row.lyrics, row.title, model)
        for row in df.itertuples()
    ]

    return df, embeddings.astype(np.float32)


if __name__ == "__main__":
    input_path = PROCESSED_DIR / "discography_clean.csv"
    if not input_path.exists():
        raise FileNotFoundError("Ejecuta primero src/clean_data.py")

    df_clean = pd.read_csv(input_path)
    df_features, song_embeddings = generate_features(df_clean)

    # 1. Matriz de vectores para el motor de similitud
    emb_path = PROCESSED_DIR / "song_embeddings.npy"
    np.save(emb_path, song_embeddings)

    # 2. Metadatos públicos (sin letras completas)
    public_cols = [
        "song_id", "era_id", "era_name", "year", "hex_color", "title",
        "vibe_rhythm", "reaction_style", "aesthetic_scene", "message_intent",
        "lyric_snippet", "genius_url"
    ]
    meta_path = PROCESSED_DIR / "songs_metadata.csv"
    df_features[public_cols].to_csv(meta_path, index=False, encoding="utf-8")

    print("\nArtefactos generados:")
    print(f" - {meta_path} ({len(df_features)} registros)")
    print(f" - {emb_path} (shape: {song_embeddings.shape})")