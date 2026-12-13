import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from src.config import PROCESSED_DIR, MODEL_NAME, OPTION_PROMPTS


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
        self.hub_bias = np.mean(np.matmul(self.song_embeddings, all_opts.T), axis=1)

    def recommend(
        self,
        user_text: str,
        vibe_rhythm: str,
        reaction_style: str,
        aesthetic_scene: str,
        message_intent: str,
        temperature: float = 0.04,
        hub_penalty: float = 0.55
    ) -> dict:
        selected_keys = [vibe_rhythm, reaction_style, aesthetic_scene, message_intent]
        quiz_vecs = [self.option_vectors[k] for k in selected_keys if k in self.option_vectors]
        quiz_vector = np.mean(quiz_vecs, axis=0)
        quiz_vector /= np.linalg.norm(quiz_vector)

        clean_text = user_text.strip()
        if len(clean_text) >= 4:
            text_vector = self.model.encode(clean_text, normalize_embeddings=True)
            user_vector = (0.65 * text_vector) + (0.35 * quiz_vector)
        else:
            user_vector = quiz_vector

        user_vector /= np.linalg.norm(user_vector)

        raw_sims = np.matmul(self.song_embeddings, user_vector)
        adjusted_scores = raw_sims - (hub_penalty * self.hub_bias)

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
        winner["match_percentage"] = match_percentage
        winner["alternatives"] = [
            {
                "title": self.df.iloc[i]["title"],
                "era_name": self.df.iloc[i]["era_name"],
                "hex_color": self.df.iloc[i]["hex_color"]
            }
            for i in runner_ups_idx
        ]
        return winner