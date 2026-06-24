from pathlib import Path

from app import app


BASE_DIR = Path(__file__).resolve().parent
SAMPLE_IMAGE = next((BASE_DIR / "metal_classification" / "Aluminium").glob("*.jpg"))


def main():
    with app.test_client() as client:
        with SAMPLE_IMAGE.open("rb") as image_file:
            response = client.post(
                "/predict",
                data={"file": (image_file, SAMPLE_IMAGE.name)},
                content_type="multipart/form-data",
            )

    print(f"status={response.status_code}")
    print(f"contains_prediction={'Prediction' in response.get_data(as_text=True)}")


if __name__ == "__main__":
    main()
