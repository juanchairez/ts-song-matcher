import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
EMOTION_MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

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

NON_SONG_PATTERNS = re.compile(
    r"(\bprologue\b|\bepilogue\b|\bforeword\b|\bliner notes\b|\bpoem\b|"
    r"\bbooklet\b|\bcover art\b|\btracklist\b|\bin summation\b|\bcredits\b|"
    r"\bvoice memo\b|\bphone call\b|\binterview\b|\bspeech\b|\bskit\b|\bintro\b|"
    r"\bmessage from\b)",
    flags=re.IGNORECASE
)

EXCLUDED_TITLE_KEYS = {
    "taylors phone call with tim mcgraw",
    "phone call with tim mcgraw",
    "a message from taylor",
}

OPTION_PROMPTS = {
    "caotico": "Everything feels chaotic, overwhelming, fast-paced, and my mind won't stop racing.",
    "nostalgico": "I feel nostalgic, reflective, missing the past, and moving at a slow melancholic pace.",
    "enfoque": "I am focused, strategic, determined to prove myself, and in a cold-headed revenge mindset.",
    "ligero": "I feel lighthearted, carefree, happy, and ready to dance and celebrate.",
    "analizar": "I overthink every single detail, replay memories, and try to analyze what went wrong.",
    "humor": "I cope with sarcasm, self-aware humor, irony, and shrugging off the drama.",
    "silencio": "I process my feelings quietly alone late at night without telling anyone.",
    "revancha": "I stand my ground fearlessly, fight back, and make no apologies.",
    "noche_auto": "Driving alone at night on the highway with the windows down and city lights.",
    "lluvia_cafe": "A quiet rainy afternoon indoors with coffee, a notebook, and deep thoughts.",
    "fiesta": "A crowded glittering party with loud music, champagne, and main character energy.",
    "ciudad_nueva": "Walking alone through a brand new city with independence and a fresh start.",
    "abrazo": "I need warmth, gentle empathy, comfort, and to feel understood.",
    "verdad_incomoda": "I need brutal honesty, a reality check, and raw emotional truth.",
    "subir_animo": "I need an empowering, high-energy confidence boost to feel unstoppable."
}