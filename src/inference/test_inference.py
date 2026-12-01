
"""Smoke test for the registered champion model."""

from datetime import datetime

from src.data.loader import load_test_data
from src.inference.predict import load_champion_model, predict_rul

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PREDICTION_DIR = PROJECT_ROOT / "artifacts" / "predictions"


def run_smoke_test():

    print("\nNASA C-MAPSS FD001 INFERENCE SMOKE TEST")
    print("=" * 55)

    # Load official test observations.
    test_df = load_test_data()

    print("Test dataset shape:", test_df.shape)

    # Select the final observed cycle for every engine.
    last_cycles = (
        test_df
        .sort_values(["unit_id", "cycle"])
        .groupby("unit_id", as_index=False)
        .tail(1)
        .sort_values("unit_id")
        .reset_index(drop=True)
    )

    print("Number of engines:", len(last_cycles))

    # Load champion model once.
    model = load_champion_model()

    # Generate predictions without using actual RUL labels.
    predictions = predict_rul(last_cycles, model=model)

    print("\nFIRST 10 PREDICTIONS")
    print("-" * 55)
    print(predictions.head(10).to_string(index=False))

    # Save predictions.
    PREDICTION_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_path = (
        PREDICTION_DIR
        / f"predictions_fd001_champion_{timestamp}.csv"
    )

    predictions.to_csv(output_path, index=False)

    print("\nINFERENCE SUMMARY")
    print("-" * 55)
    print("Total engines predicted:", len(predictions))
    print(
        "Average predicted RUL:",
        round(predictions["predicted_RUL"].mean(), 2)
    )
    print(
        "Minimum predicted RUL:",
        round(predictions["predicted_RUL"].min(), 2)
    )
    print(
        "Maximum predicted RUL:",
        round(predictions["predicted_RUL"].max(), 2)
    )
    print("Saved predictions to:", output_path)

    print("\nInference smoke test completed successfully!")


if __name__ == "__main__":
    run_smoke_test()
