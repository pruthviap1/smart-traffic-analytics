# Smart Traffic Analytics

Count cars, motorcycles, buses and trucks crossing a horizontal line in a video or camera feed. [YOLOv8n](https://docs.ultralytics.com/models/yolov8/) detects vehicles, [ByteTrack](https://docs.ultralytics.com/modes/track/) associates detections across frames and OpenCV handles video I/O and display.

## Run the example

From the repository root, use Python 3.12 in a fresh virtual environment.

```bash
python -m pip install -r requirements.txt
python app.py --demo
python -m unittest discover -v
```

The built-in example needs only Python. It replays the center positions of three simulated tracks. A car moves down, a bus moves up, and a truck remains on one side. The expected total is **two crossings**.

## Use your own video

Use authorized footage. Keep it outside version control. The first inference run may download the official `yolov8n.pt` weights. The demo above skips this step.

```bash
python app.py --video private/road.mp4 --line 0.55 --events counts.jsonl --show
python app.py --camera 0 --show
```

Press **q** to stop the preview. Omit `--show` to run headlessly. The optional events file must be new. It contains frame numbers, temporary track IDs, vehicle types and directions. No cropped images or number plates are exported. The processing FPS includes inference time and can differ from the video's source rate.

## Counting rule

[The counter](counter.py) keeps the last stable side for each track. A band extending 3.5% of frame height on either side suppresses jitter. Touching the band is insufficient. A track has to emerge on the opposite side before a crossing is counted.

Each ID counts once until a gap of more than 45 frames expires its record. This suppresses repeated counts on a reversing vehicle. It can undercount a genuine return and overcount when tracking IDs change. Directions describe the screen, so calibrate the line for each camera.

## Test coverage

The integration suite writes and decodes a tiny video with controlled detections. A separate check exercises the YOLOv8 tracking API with untrained weights and a blank frame. Neither establishes accuracy on road footage. For a meaningful benchmark, manually label a fixed clip and compare counts per category and direction, including night scenes and occlusions.
