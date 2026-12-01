
"""Integration test for the FastAPI prediction endpoint."""

import requests

from src.data.loader import load_test_data


API_URL = "http://127.0.0.1:8000/predict"


def test_prediction_api():

    # Load official test observations.
    test_df = load_test_data()

    # Select the final observation for engine 1.
    engine = (
        test_df[test_df["unit_id"] == 1]
        .sort_values("cycle")
        .tail(1)
    )

    # Convert the observation into an API request.
    payload = engine.iloc[0].to_dict()

    response = requests.post(
        API_URL,
        json=[payload],
        timeout=30,
    )

    print("HTTP Status:", response.status_code)
    print("\nAPI Response:")

    print(response.json())

    response.raise_for_status()

    result = response.json()

    assert len(result) == 1
    assert result[0]["unit_id"] == 1
    assert result[0]["predicted_RUL"] >= 0

    print("\nAPI integration test passed!")


if __name__ == "__main__":
    test_prediction_api()
