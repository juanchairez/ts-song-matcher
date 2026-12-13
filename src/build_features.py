import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from src.config import PROCESSED_DIR, MODEL_NAME


def extract_semantic_snippet(lyrics: str, title: str, model: SentenceTransformer) -> str:
    """Selecciona el par de versos consecutivos más representativo de la canción."""
    lines = [line.strip() for line in lyrics.splitlines() if line.strip()]
    clean_lines = [
        line for line in lines
        if 20 <= len(line) <= 95
        and not re.match(r"^(oh|ah|yeah|la|na|ha|ooh|mmh|\W)+$", line, re.IGNORECASE)
    ]

    if len(clean_lines) < 2:
        return clean_lines[0] if clean_lines else lines[0][:120]

    candidates = []
    seen = set()
    for i in range(len(clean_lines) - 1):
        pair = f"{clean_lines[i]} / {clean_lines[i + 1]}"
        norm_pair = re.sub(r"[^a-z0-9]", "", pair.lower())

        if clean_lines[i].lower() == clean_lines[i + 1].lower() or norm_pair in seen:
            continue

        words = re.findall(r"\b[a-z']+\b", pair.lower())
        if len(words) >= 6 and (len(set(words)) / len(words)) >= 0.55:
            seen.add(norm_pair)
            candidates.append(pair)

    if not candidates:
        return f"{clean_lines[0]} / {clean_lines[1]}"

    song_vector = model.encode(lyrics[:2000], normalize_embeddings=True)
    candidate_vectors = model.encode(candidates, normalize_embeddings=True)
    scores = np.matmul(candidate_vectors, song_vector)

    clean_title = re.sub(r"\(.*?\)", "", title).strip().lower()
    for idx, cand in enumerate(candidates):
        if clean_title and clean_title in cand.lower():
            scores[idx] -= 0.08

    return candidates[int(np.argmax(scores))]


def compute_lyric_emotions(embeddings: np.ndarray, model: SentenceTransformer) -> pd.DataFrame:
    """
    Calcula afinidad relativa [joy, sadness, anger] usando anclas de vibra
    lírica y energía musical, evitando que 'neutral' absorba el puntaje.
    """
    emotion_anchors = {
        "joy": (
            "Upbeat carefree pop dance anthem, smiling, laughing, shaking off haters, "
            "having fun at a party, feeling young, free, excited and joyful."
        ),
        "sadness": (
            "Heartbreaking slow acoustic ballad, crying alone, grief, loss, longing, "
            "nostalgia, feeling broken, lonely and melancholic."
        ),
        "anger": (
            "Fierce revenge anthem, furious betrayal, payback, karma, standing up "
            "against enemies, dramatic confrontation and unapologetic power."
        ),
    }

    labels = list(emotion_anchors.keys())
    anchor_vecs = model.encode(list(emotion_anchors.values()), normalize_embeddings=True)

    sims = np.matmul(embeddings, anchor_vecs.T)
    exp_sims = np.exp((sims - np.max(sims, axis=1, keepdims=True)) / 0.08)
    probs = np.round(exp_sims / np.sum(exp_sims, axis=1, keepdims=True), 4)

    return pd.DataFrame(probs, columns=labels)


def run_feature_engineering() -> None:
    input_path = PROCESSED_DIR / "discography_clean.csv"
    if not input_path.exists():
        raise FileNotFoundError("Ejecuta primero clean_data.py")

    df = pd.read_csv(input_path)
    print(f"\nCargando modelo de embeddings {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    lyrics_only = [row.lyrics[:1800] for row in df.itertuples()]
    print(f"Generando embeddings puros para {len(df)} canciones...")
    embeddings = model.encode(
        lyrics_only,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True
    ).astype(np.float32)

    emotion_df = compute_lyric_emotions(embeddings, model)
    df = pd.concat([df, emotion_df], axis=1)

    print("Extrayendo el verso más significativo de cada canción...")
    df["lyric_snippet"] = [
        extract_semantic_snippet(row.lyrics, row.title, model)
        for row in df.itertuples()
    ]

    emb_path = PROCESSED_DIR / "song_embeddings.npy"
    np.save(emb_path, embeddings)

    public_cols = [
        "song_id", "era_id", "era_name", "year", "hex_color",
        "title", "joy", "sadness", "anger", "lyric_snippet", "genius_url"
    ]
    meta_path = PROCESSED_DIR / "songs_metadata.csv"
    df[public_cols].to_csv(meta_path, index=False, encoding="utf-8")

    print("\nTop 5 canciones con mayor JOY:")
    print(df.nlargest(5, "joy")[["title", "era_name", "joy", "sadness"]].to_string(index=False))
    print("\nTop 5 canciones con mayor SADNESS:")
    print(df.nlargest(5, "sadness")[["title", "era_name", "sadness", "joy"]].to_string(index=False))
    print("\nTop 5 canciones con mayor ANGER:")
    print(df.nlargest(5, "anger")[["title", "era_name", "anger", "sadness"]].to_string(index=False))


if __name__ == "__main__":
    run_feature_engineering()