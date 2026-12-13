from src.recommender import SongRecommender


def print_result(case_name: str, res: dict) -> None:
    print(f"\n{'=' * 60}")
    print(f"CASO: {case_name}")
    print(f"{'=' * 60}")
    print(f"Canción:    {res['title']} ({res['era_name']}, {res['year']})")
    print(f"Afinidad:   {res['match_percentage']}%  |  Color Era: {res['hex_color']}")
    print(f"Verso:      \"{res['lyric_snippet']}\"")
    alts = ", ".join(f"{a['title']} ({a['era_name']})" for a in res["alternatives"])
    print(f"Top 2 y 3:  {alts}")


def run_benchmark(engine: SongRecommender) -> None:
    test_cases = [
        (
            "Burnout académico y cansancio silencioso",
            {
                "user_text": "Siento que me esfuerzo muchísimo todos los días pero nadie lo nota y ya estoy agotado.",
                "vibe_rhythm": "nostalgico",
                "reaction_style": "silencio",
                "aesthetic_scene": "lluvia_cafe",
                "message_intent": "abrazo",
            },
        ),
        (
            "Modo revancha y enfoque total",
            {
                "user_text": "Subestimaron lo que puedo hacer, ahora voy con todo a demostrar de qué soy capaz.",
                "vibe_rhythm": "enfoque",
                "reaction_style": "revancha",
                "aesthetic_scene": "noche_auto",
                "message_intent": "subir_animo",
            },
        ),
        (
            "Sobrepensando en madrugada",
            {
                "user_text": "No puedo dejar de darle vueltas a lo que dije ayer y siento que arruiné todo.",
                "vibe_rhythm": "caotico",
                "reaction_style": "analizar",
                "aesthetic_scene": "noche_auto",
                "message_intent": "verdad_incomoda",
            },
        ),
        (
            "Nuevo comienzo con buena energía",
            {
                "user_text": "Por fin cerré esa etapa, me siento libre y emocionado por lo que viene.",
                "vibe_rhythm": "ligero",
                "reaction_style": "humor",
                "aesthetic_scene": "ciudad_nueva",
                "message_intent": "subir_animo",
            },
        ),
    ]

    for name, payload in test_cases:
        result = engine.recommend(**payload)
        print_result(name, result)


def run_interactive(engine: SongRecommender) -> None:
    print("\n--- MODO INTERACTIVO (Escribe 'salir' para terminar) ---")
    while True:
        text = input("\nEscribe una frase sobre cómo te sientes hoy: ").strip()
        if text.lower() in {"salir", "exit", "q"}:
            break

        vibe = input("Ritmo [caotico / nostalgico / enfoque / ligero]: ").strip() or "nostalgico"
        reaction = input("Reacción [analizar / humor / silencio / revancha]: ").strip() or "analizar"
        scene = input("Escena [noche_auto / lluvia_cafe / fiesta / ciudad_nueva]: ").strip() or "lluvia_cafe"
        intent = input("Mensaje [abrazo / verdad_incomoda / subir_animo]: ").strip() or "abrazo"

        res = engine.recommend(
            user_text=text,
            vibe_rhythm=vibe,
            reaction_style=reaction,
            aesthetic_scene=scene,
            message_intent=intent,
        )
        print_result("Tu prueba personalizada", res)


if __name__ == "__main__":
    print("Cargando motor de recomendación...")
    recommender = SongRecommender()
    run_benchmark(recommender)
    run_interactive(recommender)