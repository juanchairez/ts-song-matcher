import argparse
from src.genius_api import run_ingestion
from src.clean_data import run_cleaning
from src.build_features import run_feature_engineering


def main():
    parser = argparse.ArgumentParser(description="Pipeline de datos y embeddings TS Song Match")
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Vuelve a descargar los JSON desde Genius ignorando la caché local"
    )
    args = parser.parse_args()

    print("=== ETAPA 1: Ingesta desde Genius API ===")
    run_ingestion(force_refresh=args.force_refresh)

    print("\n=== ETAPA 2: Limpieza y estandarización ===")
    run_cleaning()

    print("\n=== ETAPA 3: Extracción de embeddings y verso clave ===")
    run_feature_engineering()

    print("\nPipeline completado con éxito.")


if __name__ == "__main__":
    main()