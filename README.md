# ANPR Live Log

Reads vehicle number plates from video, stores each detection in PostgreSQL and streams it to a live web dashboard. Runs on CPU only.

```
video / RTSP ──> new.py ──HTTP POST──> api.py (FastAPI) ──> PostgreSQL
                                           │
                                           └──WebSocket──> dashboard
```

## How it works

1. **Detect** plates in each frame with a pretrained YOLO model.
2. **Track** each plate across frames with ByteTrack.
3. **Select** the 5 best crops per track, scored on sharpness, size and detector confidence.
4. **Read** those crops with PP-OCRv4 (ONNX Runtime) once the plate leaves view.
5. **Vote** on the result, correcting look-alike characters (such as `O`/`0` and `S`/`5`) for the `AA00AAA` format.
6. **Send** it to the API, skipping repeats of the same plate within a short window.
7. **Stream** newly saved rows to the dashboard over a WebSocket.

## Project layout

```
.
├── new.py               # detection, tracking, OCR
├── api.py               # REST API and WebSocket server
├── static/index.html    # live dashboard
├── docker-compose.yml   # PostgreSQL
└── .env                 # secrets (not committed)
```

## Requirements

- Python 3.10+
- PostgreSQL (via Docker Compose or installed locally)
- These model files in the project root:
  - `license_plate_best.pt`: a pretrained plate detector
  - `en_PP-OCRv4_rec_infer(1).onnx`: the text recognition model
  - `en_dict.txt`: the matching character dictionary

## Setup

### 1. Install dependencies

```bash
git clone <your-repo-url>
cd anpr
python -m venv .venv
source .venv/bin/activate
pip install ultralytics onnxruntime "opencv-python<5" lap numpy requests \
    fastapi "uvicorn[standard]" "psycopg[binary]"
```

### 2. Configure secrets

Create a `.env` file:

```
POSTGRES_PASSWORD=change_me
DATABASE_URL=postgresql://USER:change_me@localhost:5432/anpr_db
```

URL-encode special characters in `DATABASE_URL` (`@` becomes `%40`).

### 3. Start the database

```bash
docker compose up -d
```

Create the table:

```sql
CREATE TABLE IF NOT EXISTS detections (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    event_id     UUID NOT NULL UNIQUE,
    camera_id    TEXT NOT NULL,
    plate_number TEXT NOT NULL,
    confidence   REAL NOT NULL,
    image_key    TEXT,
    captured_at  TIMESTAMPTZ NOT NULL,
    received_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

## Run

Start the API from the project root:

```bash
uvicorn api:app --reload --env-file .env
```

Open <http://127.0.0.1:8000/> for the dashboard. Then, in a second terminal:

```bash
python new.py traffic.mp4                          # video file
python new.py 0                                    # webcam
python new.py rtsp://user:pass@ip:554/stream       # IP camera (experimental)
```

Press `q` in the video window to stop. The best crop for each result is saved in `crops/`.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Dashboard |
| `POST` | `/detections` | Save a detection; a repeated `event_id` is ignored |
| `GET` | `/detections` | Latest 50 detections |
| `WS` | `/ws` | Stream of newly saved detections |

Interactive docs are at `/docs`.

Example request body:

```json
{
  "event_id": "11111111-1111-1111-1111-111111111111",
  "camera_id": "cam-1",
  "plate_number": "AB12CDE",
  "confidence": 0.91,
  "captured_at": "2026-12-29T04:00:00Z"
}
```

## Settings

Constants at the top of `new.py`:

| Name | Purpose |
|---|---|
| `DET_CONF` | Minimum detector confidence |
| `TOP_K` | Crops kept per track |
| `MAX_MISSED` | Unseen frames before a track is finalised |
| `MIN_HITS` | Minimum sightings for a track to count |
| `MIN_W`, `MIN_H` | Smallest plate crop accepted |
| `REPEAT_WINDOW` | Seconds in which a repeated plate is skipped |

## Limitations

- Accuracy has not been formally measured, and distant, blurred or glare-hit plates are often misread.
- Only single-line plates are supported.
- Results appear after a vehicle leaves view, and `captured_at` records when the reading was processed.
- Live streams may lag, and there is no automatic reconnection.
- Failed sends are not retried.
- The API has no authentication. Do not expose it to the internet.

## Roadmap

- [ ] Measure accuracy on a labelled test set
- [ ] Threaded frame reader and reconnection for RTSP
- [ ] Retry queue for failed sends
- [ ] API authentication

## Privacy

Number plates are personal data. Don't commit footage or crops, and blur plates in shared screenshots. Add this to `.gitignore`:

```
.env
.venv/
crops/
*.mp4
```