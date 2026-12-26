# Hand Sign Classification (1–10)

## Run (Python 3.10–3.12)
    pip install -r requirements.txt
    streamlit run app.py

The first run needs internet to download the hand landmark model.

## Signs
- 1–5: raise that many fingers on one hand
- 6–10: one open hand (5) plus 1–5 fingers on the other

## How it works
Photo -> MediaPipe finds 21 points per hand -> fingers counted from distances
between points -> number shown.

## Train your own model (optional)
Put photos in dataset/1 ... dataset/10 (30+ each is a good start), then run
`python train.py`. The app uses model.pkl automatically once it exists.
Delete model.pkl to go back to finger counting.
