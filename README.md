# Face Attendance — Upgraded

## What changed from your original `cam_attendance.py`

**Performance**
- Face detection now runs on a downscaled frame (`DETECT_SCALE = 0.5`) instead
  of full webcam resolution, then scales boxes back up — roughly 2–4x faster
  per frame.
- Faces are resized to a fixed `200x200` and histogram-equalized before both
  training and recognition, instead of using raw variable-size crops.
- `mark_attendance` reads only the current day's CSV, not the whole log
  history, so it stays fast as your logs grow.

**Accuracy**
- Histogram equalization on both the detection frame and each face crop
  reduces sensitivity to lighting differences between capture day and
  attendance day — the #1 cause of "why doesn't it recognize me today"
  with LBPH.
- Bumped default photos-per-person from 30 → 40, and detection params
  (`scaleFactor=1.2, minNeighbors=6`) are tuned to cut false-positive face
  boxes vs. the original `1.3, 5`.
- Recognition draws the confidence score on-screen next to each name, so
  you can see *why* something did or didn't get marked instead of guessing.

**Structure**
- All logic that used to live in one script is now in `attendance_core.py`,
  shared by two interchangeable UIs — no duplicated code, no drift between
  them.

## Two front-ends, same engine

### `app_streamlit.py` — Web dashboard (recommended for looks/demo)
```bash
pip install -r requirements.txt
streamlit run app_streamlit.py
```
Tabbed interface: live attendance dashboard with charts (check-ins over
time, per-person totals), snapshot-based enroll flow, snapshot-based
recognition, and a training button. Runs in the browser.

### `gui_tkinter.py` — Native desktop app with continuous live video
```bash
pip install -r requirements.txt
python gui_tkinter.py
```
Real-time camera preview (not snapshot-based) with the same three actions
as a sidebar. Better if you want a continuous "watch the door" style feed
rather than one-photo-at-a-time.

### `cam_attendance.py` — your original CLI, left untouched for reference

## Notes / things to double check on your machine
- `cv2.face` requires `opencv-contrib-python`, not plain `opencv-python` —
  if you have both installed, uninstall `opencv-python` to avoid conflicts.
- `CONF_THRESHOLD` in `attendance_core.py` (default 65) may need tuning per
  webcam/lighting — lower it if strangers get marked, raise it if enrolled
  people get rejected too often.
- I could not run/test the camera or GUI in the sandbox that generated this
  code (no webcam, no display, no internet access there) — the code is
  syntax-checked and the data/dashboard logic was tested against your real
  attendance CSVs, but do a full run-through on your machine before your
  demo/submission.
