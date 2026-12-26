"""Finds 21 landmarks per hand with MediaPipe, and turns them into numbers."""
import os
import urllib.request
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL = "hand_landmarker.task"
URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
       "hand_landmarker/float16/1/hand_landmarker.task")

def load_detector():
    if not os.path.exists(MODEL):
        urllib.request.urlretrieve(URL, MODEL)  # first run only
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL), num_hands=2)
    return vision.HandLandmarker.create_from_options(options)

def detect(detector, image):
    """image: RGB PIL image. Returns a list of (21, 3) arrays in pixels."""
    rgb = np.ascontiguousarray(np.array(image))
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    w, h = image.size
    hands = [np.array([[p.x * w, p.y * h, p.z * w] for p in hand])
             for hand in result.hand_landmarks]
    return sorted(hands, key=lambda a: a[0, 0])  # left to right

def count_fingers(hand):
    def dist(a, b):
        return np.linalg.norm(hand[a] - hand[b])
    # index, middle, ring, little: tip is farther from the wrist than the middle joint
    count = sum(dist(tip, 0) > 1.1 * dist(tip - 2, 0) for tip in (8, 12, 16, 20))
    # thumb: tip is farther from the little-finger base than the thumb joint
    count += dist(4, 17) > 1.1 * dist(3, 17)
    return int(count)

def features(hands):
    """Fixed-length vector (2 hands x 21 points x 3), independent of position and size."""
    out = np.zeros(126)
    for i, hand in enumerate(hands[:2]):
        rel = hand - hand[0]
        rel /= np.abs(rel).max() or 1
        out[i * 63:(i + 1) * 63] = rel.ravel()
    return out
