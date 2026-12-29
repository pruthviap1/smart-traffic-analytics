"""Crossing counts over existing tracks. Independent of rendering and detection."""
from collections import Counter
from dataclasses import dataclass


@dataclass
class Track:
    side: int
    last_frame: int
    counted: bool = False


class LineCounter:
    def __init__(self, line=.55, margin=.035, ttl=45):
        if not 0 < margin < min(line, 1-line) or ttl < 1:
            raise ValueError("The band must fit inside the image and TTL must be positive")
        self.line, self.margin, self.ttl = line, margin, ttl
        self.tracks = {}
        self.counts = Counter()
        self.last_frame = -1

    def step(self, frame, observations):
        if frame <= self.last_frame:
            raise ValueError("Use a strictly increasing frame index")
        self.last_frame = frame
        self.tracks = {k: t for k, t in self.tracks.items() if frame - t.last_frame <= self.ttl}
        events, seen = [], set()
        for identity, label, cy in observations:
            if not 0 <= cy <= 1 or identity in seen:
                raise ValueError("Each track needs one normalized center per frame")
            seen.add(identity)
            side = 1 if cy > self.line + self.margin else -1 if cy < self.line - self.margin else 0
            track = self.tracks.setdefault(identity, Track(side, frame))
            track.last_frame = frame
            if not side:
                continue
            if track.side and track.side != side and not track.counted:
                direction = "down" if side == 1 else "up"
                track.counted = True
                self.counts[label, direction] += 1
                events.append({"frame": frame, "track": int(identity),
                               "class": label, "direction": direction})
            track.side = side
        return events

    def summary(self):
        return {"total": sum(self.counts.values()), "by_class_direction":
                {f"{label}/{direction}": num for (label, direction), num in sorted(self.counts.items())}}
