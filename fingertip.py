"""ติดตามปลายนิ้วสำหรับเครื่องอ่าน (MediaPipe Hand Landmarker)

อ่านด้วยนิ้วเดียวที่ครูเลือกบนหน้าเว็บ (ค่าเริ่มต้นนิ้วชี้ landmark 8)
เพราะการตามหลายนิ้วพร้อมกันทำให้การล็อกสลับไปมาระหว่างนิ้ว
นิ้วแรกที่นิ่งครบเวลาจะเป็นนิ้วอ่าน และถูกตามจนกว่าจะหายไป
"""

from __future__ import annotations

import math
from pathlib import Path
import sys

import cv2

TIP_LANDMARKS = (8,)
# landmark ปลายนิ้วของ MediaPipe แต่ละคนถนัดอ่านด้วยนิ้วต่างกัน
FINGERS = {'thumb': 4, 'index': 8, 'middle': 12}
# ชื่อมือที่ MediaPipe ตอบ; 'any' คือมือไหนก็ได้
HANDS = {'any': None, 'left': 'Left', 'right': 'Right'}
PAD_FRACTION = 0.0  # จุดอ่านจากปลายนิ้วไปทางข้อนิ้วแรก: ใช้สุดปลายนิ้ว เพราะค่า 0.5 ตกต่ำกว่าบรรทัดนูน
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def open_camera(camera_id: int, width: int, height: int, fps: int):
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    capture = cv2.VideoCapture(camera_id, backend)
    if not capture.isOpened() and backend != cv2.CAP_ANY:
        capture.release()
        capture = cv2.VideoCapture(camera_id)
    if capture.isOpened():
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FPS, fps)
    return capture


def draw_hand_skeletons(frame, hand_landmarks) -> None:
    """วาดทุกมือที่ตรวจพบด้วยโครงมือครบของ MediaPipe"""
    import mediapipe as mp

    for landmarks in hand_landmarks:
        mp.tasks.vision.drawing_utils.draw_landmarks(
            frame,
            landmarks,
            mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS,
        )


def hand_size_px(hand_landmarks, tip, width: int, height: int, landmark: int = 8) -> float | None:
    """ระยะข้อมือถึงโคนนิ้วกลาง (px) ของมือที่อ่าน มือที่ยกเข้าหากล้องจะดูใหญ่ขึ้น"""
    if tip is None or not hand_landmarks:
        return None
    hand = min(hand_landmarks, key=lambda h: math.hypot(h[landmark].x * width - tip[0],
                                                        h[landmark].y * height - tip[1]))
    return math.hypot((hand[0].x - hand[9].x) * width, (hand[0].y - hand[9].y) * height)


def fingertip_pixels(hand_landmarks, width: int, height: int,
                     pad_fraction: float = PAD_FRACTION, tips=TIP_LANDMARKS) -> list[tuple[int, int, int, int]]:
    """Map the reading point of each reading finger to clamped frame pixels.

    ``pad_fraction`` เลื่อนจุดอ่านจากปลายนิ้วเข้าหาข้อนิ้ว ค่าเริ่มต้น 0 คืออ่านที่สุดปลายนิ้ว
    """
    points = []
    for hand_index, landmarks in enumerate(hand_landmarks):
        for landmark_index in tips:
            tip, joint = landmarks[landmark_index], landmarks[landmark_index - 1]
            x = min(width - 1, max(0, round((tip.x + pad_fraction * (joint.x - tip.x)) * width)))
            y = min(height - 1, max(0, round((tip.y + pad_fraction * (joint.y - tip.y)) * height)))
            points.append((hand_index, landmark_index, x, y))
    return points


class ActiveFingertipLock:
    """ล็อกปลายนิ้วแรกที่นิ่งครบเวลาที่กำหนด"""

    def __init__(self, dwell_ms: int, radius_px: int):
        self.dwell_ms = dwell_ms
        self.radius_px = radius_px
        self.active: tuple[str, int] | None = None
        self._observed: dict[tuple[str, int], tuple[int, int, int]] = {}

    def update(
        self, candidates: list[tuple[str, int, int, int]], now_ms: int
    ) -> tuple[str, int] | None:
        if self.active is not None:
            return self.active

        present = {(hand, landmark) for hand, landmark, _, _ in candidates}
        self._observed = {
            key: value for key, value in self._observed.items() if key in present
        }
        for hand, landmark, x, y in candidates:
            key = (hand, landmark)
            previous = self._observed.get(key)
            moved = (
                previous is not None
                and math.hypot(x - previous[0], y - previous[1]) > self.radius_px
            )
            if previous is None or moved:
                self._observed[key] = (x, y, now_ms)
                continue
            if now_ms - previous[2] >= self.dwell_ms:
                self.active = key
                self._observed.clear()
                return self.active
        return None

    def reset(self) -> None:
        self.active = None
        self._observed.clear()


def labelled_fingertips(result, width: int, height: int,
                        pad_fraction: float = PAD_FRACTION, tips=TIP_LANDMARKS) -> list[tuple[str, int, int, int]]:
    """(ชื่อมือ, landmark, x, y) ของปลายนิ้วอ่านทุกนิ้วในผลตรวจจับ"""
    candidates = []
    for hand_index, landmark_index, x, y in fingertip_pixels(result.hand_landmarks, width, height, pad_fraction, tips):
        handedness = result.handedness[hand_index]
        hand = handedness[0].category_name if handedness else f"Hand {hand_index + 1}"
        candidates.append((hand, landmark_index, x, y))
    return candidates


class FingertipTracker:
    """คืนปลายนิ้วที่ล็อกไว้เป็นพิกเซลในเฟรม หรือ None"""

    def __init__(self, model_path: Path = DEFAULT_MODEL, dwell_ms: int = 250, radius_px: int = 20,
                 detector=None, grace_ms: int = 300, pad_fraction: float = PAD_FRACTION):
        self._detector = detector or _create_detector(model_path)
        self._lock = ActiveFingertipLock(dwell_ms, radius_px)
        self.pad_fraction = pad_fraction
        self.grace_ms = grace_ms  # คงการล็อกไว้ตอนตรวจจับหายไปชั่วครู่
        self._seen_ms = 0
        self.hand_present, self.hand_landmarks = False, []
        self.finger, self.hand = 'index', 'any'

    def choose(self, finger: str, hand: str) -> None:
        """ตั้งนิ้วและมือที่ใช้อ่าน ถ้าเปลี่ยนต้องล็อกนิ้วใหม่"""
        if (finger, hand) != (self.finger, self.hand):
            self.finger, self.hand = finger, hand
            self._lock.reset()

    def update(self, frame_bgr, now_ms: int) -> tuple[int, int] | None:
        import mediapipe as mp

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), max(1, int(now_ms)))
        self.hand_landmarks = result.hand_landmarks  # ใช้วาดโครงมือในภาพตัวอย่าง
        self.hand_present = bool(result.hand_landmarks)
        height, width = frame_bgr.shape[:2]
        candidates = labelled_fingertips(result, width, height, self.pad_fraction, (FINGERS[self.finger],))
        if HANDS[self.hand] is not None:  # มืออีกข้างวางบนหน้าได้โดยไม่ถูกอ่าน
            candidates = [c for c in candidates if c[0] == HANDS[self.hand]]
        active = self._lock.update(candidates, now_ms)
        if active is None:
            return None
        for hand, landmark, x, y in candidates:
            if (hand, landmark) == active:
                self._seen_ms = now_ms
                return x, y
        if now_ms - self._seen_ms > self.grace_ms:
            self._lock.reset()  # นิ้วที่อ่านออกนอกภาพแล้ว
        return None


def _create_detector(model_path: Path):
    import mediapipe as mp
 
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Hand Landmarker model not found: {model_path}\nDownload: {MODEL_URL}")
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)
