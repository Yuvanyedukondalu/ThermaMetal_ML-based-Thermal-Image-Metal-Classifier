import warnings
from pathlib import Path
from uuid import uuid4

warnings.filterwarnings("ignore")

import cv2
import joblib
import matplotlib
import numpy as np
from flask import Flask, render_template, request, url_for
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from werkzeug.utils import secure_filename

matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
DATASET_DIR = BASE_DIR / "metal_classification"
STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = STATIC_DIR / "uploads"
CHART_DIR = STATIC_DIR / "charts"

LEGACY_MODEL_PATH = MODEL_DIR / "model.sav"
LEGACY_SCALER_PATH = MODEL_DIR / "scaler.pkl"
LEGACY_CLASSES_PATH = MODEL_DIR / "class_names.npy"
LEGACY_KMEANS_PATH = MODEL_DIR / "kmeans_model.pkl"
RUNTIME_MODEL_PATH = MODEL_DIR / "model_runtime.joblib"

IMG_SIZE = 224
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

LEGACY_CLUSTER_MAP = {
    0: "Very Fast Cooling",
    1: "Fast Cooling",
    2: "Moderate Cooling",
    3: "Slow Cooling",
    4: "Very Slow Cooling",
    5: "Irregular Cooling",
}

COOLING_LABELS = [
    "Very Fast Cooling",
    "Fast Cooling",
    "Moderate Cooling",
    "Slow Cooling",
    "Very Slow Cooling",
    "Irregular Cooling",
]

metal_temp = {
    "Aluminium": (10, 90),
    "Brass": (15, 100),
    "Copper": (8, 85),
    "Iron": (25, 120),
    "Led": (5, 70),
    "Zink": (12, 95),
}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
app.config["CHART_FOLDER"] = str(CHART_DIR)


def extract_features(image_source):
    if isinstance(image_source, (str, Path)):
        image = cv2.imread(str(image_source))
    else:
        image = image_source

    if image is None:
        raise ValueError(f"Could not read image: {image_source}")

    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = []

    for color_space in (rgb, hsv):
        for channel_index in range(color_space.shape[2]):
            channel = color_space[:, :, channel_index]
            hist = cv2.calcHist([color_space], [channel_index], None, [16], [0, 256]).flatten()
            hist = hist / max(hist.sum(), 1.0)
            features.extend(hist.tolist())
            features.extend(
                [
                    float(channel.mean() / 255.0),
                    float(channel.std() / 255.0),
                    float(channel.min() / 255.0),
                    float(channel.max() / 255.0),
                ]
            )

    gray_hist = cv2.calcHist([gray], [0], None, [32], [0, 256]).flatten()
    gray_hist = gray_hist / max(gray_hist.sum(), 1.0)
    features.extend(gray_hist.tolist())

    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(sobel_x, sobel_y)
    edges = cv2.Canny(gray, 100, 200)
    hu_moments = cv2.HuMoments(cv2.moments(gray)).flatten()
    hu_moments = np.sign(hu_moments) * np.log1p(np.abs(hu_moments))

    features.extend(
        [
            float(gray.mean() / 255.0),
            float(gray.std() / 255.0),
            float(gray.min() / 255.0),
            float(gray.max() / 255.0),
            float(gradient.mean() / 255.0),
            float(gradient.std() / 255.0),
            float(edges.mean() / 255.0),
            float(cv2.Laplacian(gray, cv2.CV_64F).var() / 10000.0),
        ]
    )
    features.extend(hu_moments.astype(np.float32).tolist())

    return np.asarray(features, dtype=np.float32)


def iter_dataset_images():
    if not DATASET_DIR.exists():
        return

    for class_dir in sorted(DATASET_DIR.iterdir()):
        if not class_dir.is_dir():
            continue
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() in IMAGE_EXTENSIONS:
                yield class_dir.name, image_path


def train_runtime_classifier():
    feature_rows = []
    labels = []

    for label, image_path in iter_dataset_images():
        try:
            feature_rows.append(extract_features(image_path))
            labels.append(label)
        except ValueError:
            continue

    if len(set(labels)) < 2:
        raise RuntimeError("Not enough valid training images were found to build a runtime classifier.")

    x_train = np.vstack(feature_rows)
    y_train = np.asarray(labels)

    classifier = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=1,
        class_weight="balanced_subsample",
        oob_score=True,
    )
    classifier.fit(x_train, y_train)
    joblib.dump(classifier, RUNTIME_MODEL_PATH)

    score = getattr(classifier, "oob_score_", None)
    if score is None:
        print(f"Built runtime classifier using {len(y_train)} images.", flush=True)
    else:
        print(
            f"Built runtime classifier using {len(y_train)} images. OOB score: {score:.3f}",
            flush=True,
        )

    return classifier


def load_classifier():
    scaler = None
    classes = None
    source = "runtime"

    if RUNTIME_MODEL_PATH.exists():
        try:
            classifier = joblib.load(RUNTIME_MODEL_PATH)
            classes = np.asarray(getattr(classifier, "classes_", []), dtype=object)
            return classifier, scaler, classes, source
        except Exception as exc:
            print(f"Runtime classifier load failed, rebuilding it: {exc}", flush=True)

    source = "legacy"
    try:
        classifier = joblib.load(LEGACY_MODEL_PATH)
        if LEGACY_SCALER_PATH.exists():
            scaler = joblib.load(LEGACY_SCALER_PATH)
        if LEGACY_CLASSES_PATH.exists():
            classes = np.load(LEGACY_CLASSES_PATH, allow_pickle=True)
        else:
            classes = np.asarray(getattr(classifier, "classes_", []), dtype=object)
        return classifier, scaler, classes, source
    except Exception as exc:
        print(f"Legacy classifier load failed: {exc}", flush=True)

    source = "runtime"
    classifier = train_runtime_classifier()
    classes = np.asarray(getattr(classifier, "classes_", []), dtype=object)
    return classifier, None, classes, source


def validate_classifier(classifier, scaler, source_name):
    sample_entry = next(iter(iter_dataset_images()), None)
    if sample_entry is None:
        return classifier, scaler, source_name

    _, sample_path = sample_entry
    sample_features = extract_features(sample_path).reshape(1, -1)

    try:
        if scaler is not None:
            sample_features = scaler.transform(sample_features)
        classifier.predict(sample_features)
        return classifier, scaler, source_name
    except Exception as exc:
        print(
            f"{source_name.title()} classifier is incompatible with the current feature pipeline: {exc}",
            flush=True,
        )

    runtime_classifier = train_runtime_classifier()
    return runtime_classifier, None, "runtime"


def train_fallback_kmeans():
    cooling_points = np.asarray(list(metal_temp.values()), dtype=np.float32)
    model = KMeans(n_clusters=min(len(COOLING_LABELS), len(cooling_points)), n_init=10, random_state=42)
    model.fit(cooling_points)
    return model


def build_cluster_map(kmeans_model):
    centers = np.asarray(kmeans_model.cluster_centers_, dtype=np.float32)
    order = np.argsort(centers[:, 0] + (centers[:, 1] / 1000.0))
    mapping = {}

    for rank, cluster_id in enumerate(order):
        label_index = min(rank, len(COOLING_LABELS) - 1)
        mapping[int(cluster_id)] = COOLING_LABELS[label_index]

    return mapping


def load_kmeans():
    try:
        kmeans_model = joblib.load(LEGACY_KMEANS_PATH)
        if getattr(kmeans_model, "n_clusters", None) == len(LEGACY_CLUSTER_MAP):
            return kmeans_model, LEGACY_CLUSTER_MAP
        return kmeans_model, build_cluster_map(kmeans_model)
    except Exception as exc:
        print(f"KMeans load failed, rebuilding it: {exc}", flush=True)
        rebuilt_model = train_fallback_kmeans()
        return rebuilt_model, build_cluster_map(rebuilt_model)


classifier, scaler, classes, classifier_source = load_classifier()
classifier, scaler, classifier_source = validate_classifier(classifier, scaler, classifier_source)
if classifier_source == "runtime":
    classes = np.asarray(getattr(classifier, "classes_", []), dtype=object)
elif classes is None:
    classes = np.asarray(getattr(classifier, "classes_", []), dtype=object)

kmeans, cluster_map = load_kmeans()


def predict_with_classifier(feature_vector):
    global classifier, scaler, classes, classifier_source

    feature_row = feature_vector.reshape(1, -1)

    try:
        transformed = scaler.transform(feature_row) if scaler is not None else feature_row
        prediction = classifier.predict(transformed)[0]
        if hasattr(classifier, "predict_proba"):
            probabilities = classifier.predict_proba(transformed)[0]
            probability_labels = getattr(classifier, "classes_", classes)
        else:
            probability_labels = classes
            probabilities = np.zeros(len(probability_labels), dtype=np.float32)
            predicted_index = int(np.argmax(probability_labels == prediction))
            probabilities[predicted_index] = 1.0
        return prediction, np.asarray(probability_labels, dtype=object), np.asarray(probabilities, dtype=np.float32)
    except Exception as exc:
        if classifier_source == "runtime":
            raise RuntimeError(f"Prediction failed with runtime classifier: {exc}") from exc

        print(f"Legacy prediction failed, switching to runtime classifier: {exc}", flush=True)
        classifier = train_runtime_classifier()
        scaler = None
        classes = np.asarray(getattr(classifier, "classes_", []), dtype=object)
        classifier_source = "runtime"

        feature_row = feature_vector.reshape(1, -1)
        prediction = classifier.predict(feature_row)[0]
        probabilities = classifier.predict_proba(feature_row)[0]
        return prediction, classes, np.asarray(probabilities, dtype=np.float32)


def decode_prediction(prediction):
    if isinstance(prediction, (np.integer, int)) and len(classes) > 0:
        index = int(prediction)
        if 0 <= index < len(classes):
            return str(classes[index])
    return str(prediction)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    uploaded_file = request.files.get("file")
    if uploaded_file is None or uploaded_file.filename == "":
        return "Please choose an image file.", 400

    safe_name = secure_filename(uploaded_file.filename)
    unique_name = f"{uuid4().hex}_{safe_name}"
    upload_path = UPLOAD_DIR / unique_name
    uploaded_file.save(upload_path)

    feature_vector = extract_features(upload_path)
    prediction, probability_labels, probabilities = predict_with_classifier(feature_vector)
    metal = decode_prediction(prediction)

    confidence = float(np.max(probabilities) * 100.0) if len(probabilities) else 0.0
    time_value, temp_value = metal_temp.get(metal, (20, 90))

    cluster = int(kmeans.predict([[time_value, temp_value]])[0])
    cooling = cluster_map.get(cluster, "Unknown Cooling Pattern")

    chart_stem = uuid4().hex
    probability_chart_name = f"{chart_stem}_prob.png"
    probability_chart_path = CHART_DIR / probability_chart_name

    plt.figure(figsize=(8, 4))
    plt.bar([str(label) for label in probability_labels], probabilities)
    plt.ylabel("Probability")
    plt.title("Prediction Confidence")
    plt.tight_layout()
    plt.savefig(probability_chart_path)
    plt.close()

    cooling_chart_name = f"{chart_stem}_cooling.png"
    cooling_chart_path = CHART_DIR / cooling_chart_name
    time_axis = np.arange(0, 50, 5)
    start_temp = max(temp_value + 35, 60)
    temp_axis = np.linspace(start_temp, temp_value, len(time_axis))

    plt.figure(figsize=(8, 4))
    plt.plot(time_axis, temp_axis, marker="o")
    plt.xlabel("Time (sec)")
    plt.ylabel("Temperature")
    plt.title("Cooling Curve Forecast")
    plt.tight_layout()
    plt.savefig(cooling_chart_path)
    plt.close()

    return render_template(
        "result.html",
        image=url_for("static", filename=f"uploads/{unique_name}"),
        metal=metal,
        confidence=round(confidence, 2),
        cluster=cluster,
        cooling=cooling,
        prob_chart=url_for("static", filename=f"charts/{probability_chart_name}"),
        cooling_chart=url_for("static", filename=f"charts/{cooling_chart_name}"),
    )


if __name__ == "__main__":
    app.run()
