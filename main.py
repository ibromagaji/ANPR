import math
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import onnxruntime as ort
import requests
from ultralytics import YOLO

BASE = Path(__file__).parent
DET_MODEL_PATH = str(BASE / "license_plate_best.pt")
REC_MODEL_PATH = str(BASE / "en_PP-OCRv4_rec_infer(1).onnx")
DICT_PATH = BASE / "en_dict.txt"
CROPS_DIR = BASE / "crops"

DET_CONF = 0.3       # minimum detector confidence
TOP_K = 5            # crops kept per vehicle
MAX_MISSED = 45      # frames unseen before a vehicle counts as gone
MIN_HITS = 3         # ignore tracks seen fewer times (flicker)
MIN_W, MIN_H = 40, 12
OCR_MIN_SCORE = 0.5
MIN_CHARS = 4
REC_H, REC_MAX_W = 48, 320
API_URL = "http://127.0.0.1:8000/detections"
REPEAT_WINDOW = 5    # seconds in which the same plate is not sent again

PLATE_PATTERN = re.compile(r"^[A-Z]{2}[0-9]{2}[A-Z]{3}$")
TO_DIGIT = str.maketrans("OQDILZSGB", "000112568")
TO_LETTER = str.maketrans("012568", "OIZSGB")
CONFUSABLE = str.maketrans("OQISBZ", "001582")


@dataclass
class Track:
    hits: int = 0
    last_seen: int = 0
    shots: list = field(default_factory=list)  # (quality, det_conf, crop)

    def add(self, crop, det_conf):
        self.shots.append((quality(crop, det_conf), det_conf, crop.copy()))
        self.shots.sort(key=lambda s: s[0], reverse=True)
        del self.shots[TOP_K:]


def quality(crop, det_conf):
    """Higher is better: sharp, large, confidently detected."""
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    # Same height for every crop, so sharpness values are comparable
    gray = cv2.resize(gray, (max(1, round(REC_H * w / h)), REC_H))
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    return sharpness * math.sqrt(w * h) * det_conf


class Recognizer:
    def __init__(self):
        self.sess = ort.InferenceSession(REC_MODEL_PATH, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name
        lines = DICT_PATH.read_text(encoding="utf-8").splitlines()
        self.chars = ["<blank>"] + lines + [" "]
        n = self.sess.get_outputs()[0].shape[-1]
        if isinstance(n, int) and n != len(self.chars):
            raise ValueError(f"Model has {n} classes, dictionary gives {len(self.chars)}")
        self.allowed = np.array(
            [i == 0 or (len(c) == 1 and c.isascii() and c.isalnum())
             for i, c in enumerate(self.chars)]
        )

    def read(self, img):
        """Return (text, mean confidence) for one plate crop."""
        h, w = img.shape[:2]
        new_w = max(8, min(REC_MAX_W, math.ceil(REC_H * w / h)))
        x = cv2.resize(img, (new_w, REC_H), interpolation=cv2.INTER_CUBIC)
        x = (x.astype(np.float32) / 255.0 - 0.5) / 0.5
        preds = self.sess.run(None, {self.input: x.transpose(2, 0, 1)[None]})[0][0]
        preds = np.where(self.allowed, preds, 0.0)

        chars, scores, prev = [], [], 0
        for i, p in zip(preds.argmax(axis=1), preds.max(axis=1)):
            if i != 0 and i != prev:
                chars.append(self.chars[i])
                scores.append(p)
            prev = i
        if not chars:
            return "", 0.0
        return "".join(chars).upper(), float(np.mean(scores))


def fix_plate(text):
    """Correct look-alike characters based on their position."""
    if len(text) != 7:
        return text
    fixed = (text[:2].translate(TO_LETTER)
             + text[2:4].translate(TO_DIGIT)
             + text[4:].translate(TO_LETTER))
    return fixed if PLATE_PATTERN.match(fixed) else text


def vote(recognizer, track):
    """OCR the best crops; the text with the highest total score wins."""
    reads = defaultdict(list)
    for _, _, crop in track.shots:
        text, score = recognizer.read(crop)
        text = fix_plate(text)
        if len(text) >= MIN_CHARS and score >= OCR_MIN_SCORE:
            reads[text].append(score)
    if not reads:
        return None
    text = max(reads, key=lambda t: sum(reads[t]))
    return text, float(np.mean(reads[text])), len(reads[text])


sender = ThreadPoolExecutor(max_workers=1)
recent = {}


def send(detection):
    try:
        requests.post(API_URL, json=detection, timeout=5).raise_for_status()
    except requests.RequestException as e:
        print(f"Could not send {detection['plate_number']}: {e}")


def is_repeat(text):
    key = text.translate(CONFUSABLE)  # used only for comparing
    now = time.monotonic()
    repeat = now - recent.get(key, float("-inf")) < REPEAT_WINDOW
    recent[key] = now
    return repeat


def on_plate(detection, crop):
    """Called once per tracker ID: save the crop and send the result."""
    if is_repeat(detection["plate_number"]):
        return
    print(f"{detection['plate_number']}  conf={detection['confidence']:.2f}  "
          f"agreed={detection['agreed']}")
    CROPS_DIR.mkdir(exist_ok=True)
    name = f"{detection['plate_number']}_{detection['event_id'][:8]}.jpg"
    cv2.imwrite(str(CROPS_DIR / name), crop)
    sender.submit(send, detection)


def finalize(recognizer, track):
    if track.hits < MIN_HITS or not track.shots:
        return
    result = vote(recognizer, track)
    if result is None:
        print("Vehicle left, but no readable plate")
        return
    text, confidence, agreed = result
    on_plate(
        {
            "event_id": str(uuid4()),
            "camera_id": "cam-1",
            "plate_number": text,
            "confidence": min(confidence, 1.0),
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "agreed": agreed,
        },
        track.shots[0][2],
    )


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else "0"
    cap = cv2.VideoCapture(int(arg) if arg.isdigit() else arg)
    if not cap.isOpened():
        sys.exit(f"Could not open video source: {arg}")

    detector = YOLO(DET_MODEL_PATH)
    recognizer = Recognizer()
    tracks = {}
    frame_idx = 0

    cv2.namedWindow("ANPR", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow("ANPR", 1280, 720)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        fh, fw = frame.shape[:2]
        display = frame.copy()  # draw here so crops stay clean

        boxes = detector.track(
            frame, persist=True, tracker="bytetrack.yaml",
            conf=DET_CONF, device="cpu", verbose=False,
        )[0].boxes

        if boxes.id is not None:
            for xyxy, tid, conf in zip(boxes.xyxy.int().tolist(),
                                       boxes.id.int().tolist(),
                                       boxes.conf.tolist()):
                x1, y1 = max(0, xyxy[0]), max(0, xyxy[1])
                x2, y2 = min(fw, xyxy[2]), min(fh, xyxy[3])
                track = tracks.setdefault(tid, Track())
                track.hits += 1
                track.last_seen = frame_idx

                # Skip tiny plates and ones cut off by the frame edge
                cut_off = x1 <= 1 or y1 <= 1 or x2 >= fw - 1 or y2 >= fh - 1
                if x2 - x1 >= MIN_W and y2 - y1 >= MIN_H and not cut_off:
                    track.add(frame[y1:y2, x1:x2], conf)

                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(display, f"#{tid}", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        gone = [t for t, tr in tracks.items() if frame_idx - tr.last_seen > MAX_MISSED]
        for tid in gone:
            finalize(recognizer, tracks.pop(tid))  # pop frees the crops

        cv2.imshow("ANPR", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Vehicles still in view when the video ends
    for track in tracks.values():
        finalize(recognizer, track)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()