"""Optional: train on your own photos stored as dataset/1/*.jpg ... dataset/10/*.jpg"""
from pathlib import Path
import joblib
from PIL import Image, ImageOps
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from hands import load_detector, detect, features

detector = load_detector()
X, y = [], []
for label in range(1, 11):
    for path in Path("dataset", str(label)).glob("*"):
        if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        image.thumbnail((1280, 1280))
        hands = detect(detector, image)
        if hands:
            X.append(features(hands))
            y.append(label)

if any(y.count(label) < 5 for label in range(1, 11)):
    raise SystemExit("Need at least 5 usable photos for every number from 1 to 10.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))
joblib.dump(model, "model.pkl")
print("Saved model.pkl")
