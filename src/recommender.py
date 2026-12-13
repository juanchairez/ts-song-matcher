import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from src.config import PROCESSED_DIR, MODEL_NAME, OPTION_PROMPTS

# Coordenadas emocionales objetivo: [joy, sadness, anger] en [0.0 a 1.0]
OPTION_EMOTION_TARGETS = {
    "ligero":          [0.85, 0.05, 0.05],
    "subir_animo":     [0.80, 0.05, 0.10],
    "fiesta":          [0.85, 0.05, 0.05],
    "ciudad_nueva":    [0.65, 0.15, 0.05],
    "humor":           [0.55, 0.15, 0.15],
    "enfoque":         [0.20, 0.10, 0.55],
    "revancha":        [0.15, 0.10, 0.80],
    "noche_auto":      [0.25, 0.40, 0.15],
    "analizar":        [0.10, 0.55, 0.20],
    "abrazo":          [0.25, 0.65, 0.05],
    "caotico":         [0.15, 0.45, 0.40],
    "lluvia_cafe":     [0.10, 0.75, 0.05],
    "nostalgico":      [0.15, 0.80, 0.05],
    "silencio":        [0.05, 0.80, 0.10],
    "verdad_incomoda": [0.05, 0.65, 0.30],
}


def format_display_title(title: str) -> str:
    """Asegura que no aparezca '(Taylor's Version)' en el título final."""
    return re.sub(
        r"\s*[\(\[]taylor['’´]?s\s+version[\)\]]",
        "",
        str(title),
        flags=re.IGNORECASE
    ).strip()


class SongRecommender:
    def __init__(self):
        self.df = pd.read_csv(PROCESSED_DIR / "songs_metadata.csv")
        self.song_embeddings = np.load(PROCESSED_DIR / "song_embeddings.npy")
        self.model = SentenceTransformer(MODEL_NAME)

        self.option_vectors = {
            key: self.model.encode(prompt, normalize_embeddings=True)
            for key, prompt in OPTION_PROMPTS.items()
        }
        all_opts = np.stack(list(self.option_vectors.values()))
        self.default_quiz_vector = np.mean(all_opts, axis=0)
        self.default_quiz_vector /= np.linalg.norm(self.default_quiz_vector)
        self.hub_bias = np.mean(np.matmul(self.song_embeddings, all_opts.T), axis=1)

    def recommend(
        self,
        user_text: str,
        vibe_rhythm: str,
        reaction_style: str,
        aesthetic_scene: str,
        message_intent: str,
        temperature: float = 0.04,
        hub_penalty: float = 0.50,
        emotion_weight: float = 0.38
    ) -> dict:
        selected_keys = [
            k.strip().lower()
            for k in (vibe_rhythm, reaction_style, aesthetic_scene, message_intent)
            if isinstance(k, str)
        ]
        quiz_vecs = [self.option_vectors[k] for k in selected_keys if k in self.option_vectors]

        if quiz_vecs:
            quiz_vector = np.mean(quiz_vecs, axis=0)
            quiz_vector /= np.linalg.norm(quiz_vector)
        else:
            # Respaldo seguro si ninguna opción coincide con el catálogo
            quiz_vector = self.default_quiz_vector

        clean_text = user_text.strip() if isinstance(user_text, str) else ""
        word_count = len(clean_text.split())
        if word_count >= 5:
            text_weight = 0.65
        elif word_count >= 1 and len(clean_text) >= 4:
            text_weight = 0.35
        else:
            text_weight = 0.0

        if text_weight > 0:
            text_vector = self.model.encode(clean_text, normalize_embeddings=True)
            user_vector = (text_weight * text_vector) + ((1.0 - text_weight) * quiz_vector)
        else:
            user_vector = quiz_vector

        norm = np.linalg.norm(user_vector)
        user_vector = user_vector / norm if norm > 0 else self.default_quiz_vector

        # 1. Similitud semántica menos sesgo de canción comodín
        raw_sims = np.matmul(self.song_embeddings, user_vector)
        adjusted_scores = raw_sims - (hub_penalty * self.hub_bias)

        # 2. Distancia emocional 3D [joy, sadness, anger]
        if {"joy", "sadness", "anger"}.issubset(self.df.columns):
            targets = [OPTION_EMOTION_TARGETS[k] for k in selected_keys if k in OPTION_EMOTION_TARGETS]
            desired_emotion = np.mean(targets, axis=0) if targets else np.array([0.33, 0.33, 0.33])
            song_emotions = self.df[["joy", "sadness", "anger"]].values
            emotion_dist = np.linalg.norm(song_emotions - desired_emotion, axis=1)
            adjusted_scores -= emotion_weight * emotion_dist

        # 3. Selección Top-3 con Softmax controlado
        top_k_idx = np.argsort(adjusted_scores)[::-1][:3]
        top_scores = adjusted_scores[top_k_idx]

        exp_scores = np.exp((top_scores - np.max(top_scores)) / temperature)
        probs = exp_scores / np.sum(exp_scores)
        chosen_pos = int(np.random.choice(len(top_k_idx), p=probs))

        winner_idx = top_k_idx[chosen_pos]
        runner_ups_idx = [i for i in top_k_idx if i != winner_idx]

        raw_sim_winner = float(raw_sims[winner_idx])
        match_percentage = int(np.clip(75 + (raw_sim_winner * 45), 76, 98))

        winner = self.df.iloc[winner_idx].to_dict()
        winner["title"] = format_display_title(winner["title"])
        winner["match_percentage"] = match_percentage
        winner["alternatives"] = [
            {
                "title": format_display_title(self.df.iloc[i]["title"]),
                "era_name": self.df.iloc[i]["era_name"],
                "hex_color": self.df.iloc[i]["hex_color"]
            }
            for i in runner_ups_idx
        ]
        return winner