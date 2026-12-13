from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from src.recommender import SongRecommender

# Instancia global cargada al iniciar la aplicación
ml_models: dict[str, SongRecommender] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    ml_models["recommender"] = SongRecommender()
    yield
    ml_models.clear()


app = FastAPI(
    title="Taylor Swift Semantic Song Match API",
    description="Motor de recomendación semántica y emocional basado en embeddings.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RecommendationRequest(BaseModel):
    user_text: str = Field(
        default="",
        max_length=500,
        description="Texto libre sobre cómo se siente el usuario hoy.",
        examples=["cansado de estudiar pero con ganas de salir adelante"],
    )
    vibe_rhythm: Literal["caotico", "nostalgico", "enfoque", "ligero"]
    reaction_style: Literal["analizar", "humor", "silencio", "revancha"]
    aesthetic_scene: Literal["noche_auto", "lluvia_cafe", "fiesta", "ciudad_nueva"]
    message_intent: Literal["abrazo", "verdad_incomoda", "subir_animo"]


class AlternativeSong(BaseModel):
    title: str
    era_name: str
    hex_color: str


class RecommendationResponse(BaseModel):
    song_id: int
    title: str
    era_name: str
    year: int
    hex_color: str
    match_percentage: int
    lyric_snippet: str
    genius_url: str
    joy: float
    sadness: float
    anger: float
    alternatives: list[AlternativeSong]


@app.get("/health", tags=["System"])
def health_check():
    """Endpoint de monitoreo para Docker y AWS."""
    is_ready = "recommender" in ml_models
    if not is_ready:
        raise HTTPException(status_code=503, detail="Modelo aún no inicializado")
    return {
        "status": "ok",
        "catalog_size": len(ml_models["recommender"].df),
    }


@app.post("/recommend", response_model=RecommendationResponse, tags=["Inference"])
def recommend_song(payload: RecommendationRequest):
    recommender = ml_models.get("recommender")
    if recommender is None:
        raise HTTPException(status_code=503, detail="Motor de recomendación no disponible")

    result = recommender.recommend(
        user_text=payload.user_text,
        vibe_rhythm=payload.vibe_rhythm,
        reaction_style=payload.reaction_style,
        aesthetic_scene=payload.aesthetic_scene,
        message_intent=payload.message_intent,
    )
    return result