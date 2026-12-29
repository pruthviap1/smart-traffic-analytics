"""Directional traffic counting from a local camera or file."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from counter import LineCounter

VEHICLES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def demo():
    counter = LineCounter()
    events = []
    for frame, y in enumerate([.23, .50, .56, .58, .63, .7, .75]):
        events += counter.step(frame, [(10, "car", y), (4, "bus", 1-y), (5, "truck", .8)])
    return {"mode": "simulated tracks", "events": events, **counter.summary()}


def detect(model, frame, confidence):
    result = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False,
                         classes=list(VEHICLES), conf=confidence, imgsz=640)[0]
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []
    ids = boxes.id.int().cpu().tolist()
    labels = boxes.cls.int().cpu().tolist()
    xyxy = boxes.xyxy.cpu().tolist()
    return [(i, VEHICLES[c], coords) for i, c, coords in zip(ids, labels, xyxy, strict=True)
            if c in VEHICLES]


def process(capture, model, counter, confidence=.35, show=False, sink=None):
    import cv2
    started = perf_counter()
    n = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        height, width = image.shape[:2]
        boxes = detect(model, image, confidence)
        observations = [(i, label, max(0, min(1, (box[1] + box[3]) / (2 * height))))
                        for i, label, box in boxes]
        events = counter.step(n, observations)
        if sink:
            for event in events:
                sink.write(json.dumps(event) + "\n")
        n += 1
        if show:
            y = round(height * counter.line)
            cv2.line(image, (0, y), (width-1, y), (50, 210, 245), 2)
            for identity, label, coords in boxes:
                x1, y1, x2, y2 = map(round, coords)
                cv2.rectangle(image, (x1, y1), (x2, y2), (40, 240, 145), 2)
                cv2.putText(image, f"{label} {identity}", (x1, max(19, y1-4)),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, (40, 240, 145), 2)
            cv2.putText(image, f"Crossings {sum(counter.counts.values())}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
            cv2.imshow("Vehicle flow", image)
            if cv2.waitKey(1) & 255 == ord("q"):
                break
    if n == 0:
        raise ValueError("Source contained no readable frames")
    return {"frames": n, "processing_fps": round(n / max(perf_counter()-started, .001), 2),
            **counter.summary()}


def main():
    from contextlib import nullcontext
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--video", type=Path)
    source.add_argument("--camera", type=int)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--line", type=float, default=.55)
    parser.add_argument("--conf", type=float, default=.35)
    parser.add_argument("--events", type=Path, help="New JSONL file for crossing events")
    args = parser.parse_args()
    if args.demo:
        print(json.dumps(demo(), indent=2))
        return
    if not 0 < args.conf <= 1:
        parser.error("Confidence must be in (0, 1]")
    if args.video and not args.video.is_file():
        parser.error("Provide a local video file")
    import cv2
    from ultralytics import YOLO

    counter = LineCounter(args.line)
    model = YOLO("yolov8n.pt")
    capture = cv2.VideoCapture(str(args.video) if args.video else args.camera)
    try:
        if not capture.isOpened():
            parser.error("Could not open camera or video")
        with (args.events.open("x", encoding="utf-8") if args.events else nullcontext()) as sink:
            result = process(capture, model, counter, args.conf, args.show, sink)
            print(json.dumps(result, indent=2))
    finally:
        capture.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
