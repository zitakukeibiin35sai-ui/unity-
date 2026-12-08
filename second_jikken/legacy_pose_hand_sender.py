"""カメラの骨格・手指座標と関節角度を、UDP JSONでUnityへ送る。

同じフォルダーの README.md に設定・データ形式・計算方法を記載。
python legacy_pose_hand_sender.py で開始。Esc または Ctrl+C で終了。
"""
import json
import math
import os
import socket
import time
from collections import deque
from collections.abc import Sequence
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.components.containers.landmark import Landmark, NormalizedLandmark
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarkerResult
from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarkerResult

# ================== 設定(ここを書き換える) ==================
CAM_NAME = "B"                      # PC①は "A"、PC②は "B"
CAMERA_INDEX = 0                    # カメラが開かない時は 1 や 2 に変更
TARGET_IP = "127.0.0.1"          # Unityを実行するPCのIPv4アドレス
TARGET_PORT = 5005                  # Unity側の listenPort と一致させる
MODEL_PATH = "pose_landmarker_heavy.task"
HAND_MODEL_PATH = "hand_landmarker.task"
SHOW_WINDOW = True                  # 確認用ウィンドウを出すか
MIN_VISIBILITY = 0.5
MAX_HAND_WRIST_DISTANCE = 0.12       # 画像の対角長に対する手首対応付けの許容距離
DETECTION_WINDOW_SECONDS = 5.0
# (伸ばしたときの平均屈曲角, 握ったときの平均屈曲角)。左右別に調整可能。
FINGER_CURL_RANGES = {
    side: {
        "thumb": (0.0, 60.0),
        "index": (0.0, 90.0),
        "middle": (0.0, 90.0),
        "ring": (0.0, 90.0),
        "pinky": (0.0, 90.0),
    }
    for side in ("left", "right", "unknown")
}

# (0％の角度, 100％の角度)。本人の可動域に合わせて左右別に変更できる。
JOINT_RANGES = {
    "left_elbow": (0.0, 150.0),
    "right_elbow": (0.0, 150.0),
    "left_knee": (0.0, 150.0),
    "right_knee": (0.0, 150.0),
    "left_shoulder": (0.0, 180.0),
    "right_shoulder": (0.0, 180.0),
    "left_wrist": (0.0, 90.0),
    "right_wrist": (0.0, 90.0),
}
# =============================================================

JOINT_POINTS = {
    "left_elbow": (11, 13, 15),
    "right_elbow": (12, 14, 16),
    "left_knee": (23, 25, 27),
    "right_knee": (24, 26, 28),
    "left_shoulder": (13, 11, 23),
    "right_shoulder": (14, 12, 24),
}
CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
]
FINGER_POINTS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
HAND_CONNECTIONS = [
    (0, 1), (0, 5), (5, 9), (9, 13), (13, 17), (17, 0),
    *[(indices[i], indices[i + 1]) for indices in FINGER_POINTS.values() for i in range(3)],
]
FINGER_LABELS = {
    "thumb": "親指", "index": "人差し指", "middle": "中指", "ring": "薬指", "pinky": "小指",
}
SIDE_LABELS = {"left": "左手", "right": "右手", "unknown": "左右不明"}
SOURCE_LABELS = {
    "pose": "全身との対応", "hand_model": "手の左右推定",
    "unknown": "左右を判定できません", "ambiguous": "左右の推定が矛盾",
}
REASON_LABELS = {
    "pose_not_detected": "全身が未検出",
    "hand_not_matched": "手との対応が不明",
    "low_visibility_or_invalid_point": "隠れ・低信頼度・無効な座標",
    "invalid_hand_point": "手の座標が無効",
    "coincident_points": "点が重なり計算できません",
    "non_finite_coordinates": "座標が無効",
}

Vector = tuple[float, float, float]


class PointData(TypedDict):
    x: float
    y: float
    z: float
    visibility: float
    valid: bool


class JointData(TypedDict):
    name: str
    valid: bool
    reason: str
    inner_angle_deg: float
    angle_deg: float
    bend_percent: float


class HandData(TypedDict):
    side: str
    image_pts: list[PointData]
    world_pts: list[PointData]


class FingerData(TypedDict):
    name: str
    valid: bool
    reason: str
    curl_angle_deg: float
    open_percent: float


class HandCheck(TypedDict):
    side: str
    side_source: str
    hand_index: int
    width_px: float
    height_px: float
    fingers: list[FingerData]


class PoseData(TypedDict):
    schema_version: int
    cam: str
    t: float
    tracked: bool
    pts: list[list[float]]
    world_pts: list[PointData]
    joints: list[JointData]
    hands: list[HandData]
    finger_hands: list[HandCheck]


def xyz(point: Landmark | NormalizedLandmark) -> Vector:
    return (point.x, point.y, point.z)


def point_data(point: Landmark | NormalizedLandmark, visibility: float) -> PointData:
    finite = all(math.isfinite(v) for v in (*xyz(point), visibility))
    return {
        "x": point.x if finite else 0.0,
        "y": point.y if finite else 0.0,
        "z": point.z if finite else 0.0,
        "visibility": visibility if finite else 0.0,
        "valid": finite and visibility >= MIN_VISIBILITY,
    }


def inner_angle(a: Vector, b: Vector, c: Vector) -> float:
    """余弦定理で、Bを頂点とする内角（度）を求める。"""
    ab = math.dist(a, b)
    bc = math.dist(b, c)
    ac = math.dist(a, c)
    if not all(math.isfinite(v) for v in (ab, bc, ac)):
        raise ValueError("non_finite_coordinates")
    if ab < 1e-6 or bc < 1e-6:
        raise ValueError("coincident_points")
    cosine = (ab * ab + bc * bc - ac * ac) / (2.0 * ab * bc)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def bend_percent(angle: float, limits: tuple[float, float]) -> float:
    low, high = limits
    if not all(math.isfinite(v) for v in (angle, low, high)) or high <= low:
        raise ValueError("可動域は有限値で、0％の角度 < 100％の角度にしてください。")
    return max(0.0, min(100.0, 100.0 * (angle - low) / (high - low)))


def invalid_joint(name: str, reason: str) -> JointData:
    return {
        "name": name, "valid": False, "reason": reason,
        "inner_angle_deg": 0.0, "angle_deg": 0.0, "bend_percent": 0.0,
    }


def measure_joint(name: str, a: Vector, b: Vector, c: Vector) -> JointData:
    try:
        inner = inner_angle(a, b, c)
    except ValueError as error:
        return invalid_joint(name, str(error))
    angle = inner if name.endswith("_shoulder") else 180.0 - inner
    return {
        "name": name, "valid": True, "reason": "",
        "inner_angle_deg": inner,
        "angle_deg": angle,
        "bend_percent": bend_percent(angle, JOINT_RANGES[name]),
    }


def match_hands(
    pose: Sequence[NormalizedLandmark],
    hands: HandLandmarkerResult,
    width: int,
    height: int,
) -> dict[str, int]:
    # 左右ラベルだけで決めず、同じ画像上の手首の位置でPoseとHandを対応付ける。
    candidates: list[tuple[float, str, int]] = []
    diagonal = math.hypot(width, height)
    for side, wrist in (("left", 15), ("right", 16)):
        p = pose[wrist]
        if not point_data(p, p.visibility or 0.0)["valid"]:
            continue
        for index, hand in enumerate(hands.hand_landmarks):
            h = hand[0]
            distance = math.hypot((p.x - h.x) * width, (p.y - h.y) * height) / diagonal
            if distance <= MAX_HAND_WRIST_DISTANCE:
                candidates.append((distance, side, index))
    matched: dict[str, int] = {}
    for _, side, index in sorted(candidates):
        if side not in matched and index not in matched.values():
            matched[side] = index
    return matched


def measure_fingers(hand: Sequence[Landmark], side: str) -> list[FingerData]:
    fingers: list[FingerData] = []
    for name, indices in FINGER_POINTS.items():
        try:
            a, b, c, d = (xyz(hand[i]) for i in indices)
            curl = ((180.0 - inner_angle(a, b, c)) + (180.0 - inner_angle(b, c, d))) / 2.0
        except ValueError as error:
            fingers.append({
                "name": name, "valid": False, "reason": str(error),
                "curl_angle_deg": 0.0, "open_percent": 0.0,
            })
        else:
            fingers.append({
                "name": name, "valid": True, "reason": "",
                "curl_angle_deg": curl,
                "open_percent": 100.0 - bend_percent(curl, FINGER_CURL_RANGES[side][name]),
            })
    return fingers


def check_hands(
    pose_result: PoseLandmarkerResult,
    hand_result: HandLandmarkerResult,
    width: int,
    height: int,
) -> list[HandCheck]:
    matched = (
        match_hands(pose_result.pose_landmarks[0], hand_result, width, height)
        if pose_result.pose_landmarks else {}
    )
    sides = {index: side for side, index in matched.items()}
    checks: list[HandCheck] = []
    for index, (image_points, world_points) in enumerate(zip(
        hand_result.hand_landmarks, hand_result.hand_world_landmarks,
    )):
        side = sides.get(index, "unknown")
        source = "pose" if index in sides else "unknown"
        if side == "unknown" and index < len(hand_result.handedness):
            categories = hand_result.handedness[index]
            if categories:
                category = categories[0]
                label = (category.category_name or "").lower()
                if label in ("left", "right") and (category.score or 0.0) >= 0.5:
                    side, source = label, "hand_model"
        finite = [p for p in image_points if math.isfinite(p.x) and math.isfinite(p.y)]
        checks.append({
            "side": side, "side_source": source, "hand_index": index,
            "width_px": (max(p.x for p in finite) - min(p.x for p in finite)) * width if finite else 0.0,
            "height_px": (max(p.y for p in finite) - min(p.y for p in finite)) * height if finite else 0.0,
            "fingers": measure_fingers(world_points, side),
        })
    # 左右が重複する場合は推測で決めず、Pose対応のない側を不明として扱う。
    for side in ("left", "right"):
        duplicates = [check for check in checks if check["side"] == side]
        if len(duplicates) > 1:
            for check in duplicates:
                if check["side_source"] != "pose":
                    check["side"], check["side_source"] = "unknown", "ambiguous"
                    check["fingers"] = measure_fingers(
                        hand_result.hand_world_landmarks[check["hand_index"]], "unknown",
                    )
    return checks


class HandDetectionStats:
    def __init__(self) -> None:
        self.samples: deque[tuple[float, set[str]]] = deque()

    def update(self, now: float, checks: Sequence[HandCheck]) -> dict[str, float]:
        self.samples.append((now, {check["side"] for check in checks}))
        while self.samples and self.samples[0][0] < now - DETECTION_WINDOW_SECONDS:
            self.samples.popleft()
        return {
            side: 100.0 * sum(bool(sides) if side == "any" else side in sides
                              for _, sides in self.samples) / len(self.samples)
            for side in ("left", "right", "any")
        }


@lru_cache(maxsize=1)
def japanese_font() -> ImageFont.FreeTypeFont:
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in ("meiryo.ttc", "YuGothM.ttc", "msgothic.ttc"):
        path = fonts / name
        if path.is_file():
            return ImageFont.truetype(str(path), 20)
    raise FileNotFoundError(f"日本語表示用のフォントがありません: {fonts}")


def draw_status_panel(
    checks: Sequence[HandCheck], rates: dict[str, float], fps: float,
    joints: Sequence[JointData], tracked: bool,
) -> np.ndarray:
    panel = Image.new("RGB", (1000, 820), (25, 25, 25))
    draw = ImageDraw.Draw(panel)
    font = japanese_font()

    def text(message: str, x: int, y: int, color: tuple[int, int, int] = (230, 230, 230)) -> None:
        draw.text((x, y), message, font=font, fill=color)

    def bar(x: int, y: int, percent: float, color: tuple[int, int, int]) -> None:
        draw.rectangle((x, y, x + 450, y + 12), fill=(65, 65, 65))
        width = round(450 * percent / 100.0)
        if width:
            draw.rectangle((x, y, x + width, y + 12), fill=color)

    def reason_label(reason: str) -> str:
        return REASON_LABELS.get(reason, f"計算不可（{reason}）")

    text(f"骨格・指の確認　｜　処理速度：{fps:.1f} フレーム／秒", 20, 10)
    text(f"直近{DETECTION_WINDOW_SECONDS:g}秒の手の検出率："
         f"左 {rates['left']:.0f}％　右 {rates['right']:.0f}％　いずれか {rates['any']:.0f}％", 20, 42)
    text("指の開き：握る側が０％、まっすぐ伸ばす側が１００％", 20, 78)
    columns: list[HandCheck | None] = list(sorted(checks, key=lambda check: check["side"]))[:2]
    missing = [side for side in ("left", "right") if not any(c["side"] == side for c in checks)]
    while len(columns) < 2:
        columns.append(None)
    for column, check in enumerate(columns):
        x = 20 + column * 500
        if check is None:
            side = missing.pop(0) if missing else "unknown"
            text(f"{SIDE_LABELS[side]}：未検出", x, 112, (255, 190, 60))
            for row, name in enumerate(FINGER_POINTS):
                text(f"{FINGER_LABELS[name]}：測定できません（未検出）", x, 178 + row * 50,
                     (150, 150, 150))
            continue
        text(f"{SIDE_LABELS[check['side']]}（{SOURCE_LABELS[check['side_source']]}）", x, 112)
        text(f"手の大きさ：{check['width_px']:.0f} × {check['height_px']:.0f} 画素", x, 142)
        for row, finger in enumerate(check["fingers"]):
            y = 178 + row * 50
            if not finger["valid"]:
                text(f"{FINGER_LABELS[finger['name']]}：測定できません", x, y, (255, 190, 60))
                text(reason_label(finger["reason"]), x, y + 22, (150, 150, 150))
                continue
            text(f"{FINGER_LABELS[finger['name']]}：{finger['open_percent']:.0f}％　"
                 f"曲がり {finger['curl_angle_deg']:.1f}度", x, y)
            bar(x, y + 28, finger["open_percent"], (70, 200, 80))

    text("全身の関節：曲げる・腕を上げるほど％が増えます", 20, 440)
    text("全身を検出しています" if tracked else "全身が未検出です。肩・肘・膝を画面に入れてください。",
         20, 470, (140, 210, 255) if tracked else (255, 190, 60))
    joint_map = {joint["name"]: joint for joint in joints}
    for column, (side, label) in enumerate((("left", "左"), ("right", "右"))):
        x = 20 + column * 500
        for row, (name, joint_label) in enumerate((
            ("shoulder", "肩（腕上げ）"), ("elbow", "肘"), ("knee", "膝"), ("wrist", "手首"),
        )):
            y = 510 + row * 48
            joint = joint_map.get(f"{side}_{name}")
            if not tracked or joint is None or not joint["valid"]:
                reason = "全身が未検出" if not tracked else (
                    reason_label(joint["reason"]) if joint is not None else "データがありません"
                )
                text(f"{label}{joint_label}：{reason}", x, y, (255, 190, 60))
                continue
            text(f"{label}{joint_label}：{joint['angle_deg']:.1f}度　／　"
                 f"{joint['bend_percent']:.0f}％", x, y)
            bar(x, y + 28, joint["bend_percent"], (80, 160, 240))
    text("角度・％は推定値です。表示できても、認識が正確とは限りません。", 20, 720, (255, 190, 60))
    text("左右は本人基準です。カメラ映像だけ鏡のように左右反転します。", 20, 750)
    text("１本ずつ指を動かして確認してください。どちらかの画面で Esc キーを押すと終了。", 20, 780)
    return cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR)


def build_packet(
    pose_result: PoseLandmarkerResult,
    hand_result: HandLandmarkerResult,
    width: int,
    height: int,
) -> PoseData:
    packet: PoseData = {
        "schema_version": 2, "cam": CAM_NAME, "t": time.time(),
        "tracked": False, "pts": [], "world_pts": [], "joints": [], "hands": [],
        "finger_hands": check_hands(pose_result, hand_result, width, height),
    }
    if not pose_result.pose_landmarks or not pose_result.pose_world_landmarks:
        packet["joints"] = [invalid_joint(name, "pose_not_detected") for name in JOINT_RANGES]
        return packet

    pose = pose_result.pose_landmarks[0]
    world = pose_result.pose_world_landmarks[0]
    packet["tracked"] = True
    for p, w in zip(pose, world):
        visibility = p.visibility or 0.0
        image_point = point_data(p, visibility)
        packet["pts"].append([
            image_point["x"], image_point["y"], image_point["z"], image_point["visibility"],
        ])
        packet["world_pts"].append(point_data(w, visibility))

    for name, indices in JOINT_POINTS.items():
        if not all(packet["world_pts"][i]["valid"] for i in indices):
            packet["joints"].append(invalid_joint(name, "low_visibility_or_invalid_point"))
        else:
            a, b, c = (xyz(world[i]) for i in indices)
            packet["joints"].append(measure_joint(name, a, b, c))

    matched = match_hands(pose, hand_result, width, height)
    for side, elbow, wrist in (("left", 13, 15), ("right", 14, 16)):
        name = f"{side}_wrist"
        if side not in matched:
            packet["joints"].append(invalid_joint(name, "hand_not_matched"))
            continue
        index = matched[side]
        hand = hand_result.hand_landmarks[index]
        hand_world = hand_result.hand_world_landmarks[index]
        # Handのvisibilityは未提供。1は信頼度ではなく「検出済み」のマーカー。
        hand_points = [point_data(p, 1.0) for p in hand_world]
        packet["hands"].append({
            "side": side,
            "image_pts": [point_data(p, 1.0) for p in hand],
            "world_pts": hand_points,
        })
        if not all(packet["world_pts"][i]["valid"] for i in (elbow, wrist)):
            packet["joints"].append(invalid_joint(name, "low_visibility_or_invalid_point"))
        elif not all(hand_points[i]["valid"] for i in (0, 9)):
            packet["joints"].append(invalid_joint(name, "invalid_hand_point"))
        else:
            # 原点の異なる2モデルをそのまま混ぜない。手首→中指付け根の
            # ベクトルをPoseの手首へ平行移動する（軸の整合を仮定した概算）。
            palm = (
                world[wrist].x + hand_world[9].x - hand_world[0].x,
                world[wrist].y + hand_world[9].y - hand_world[0].y,
                world[wrist].z + hand_world[9].z - hand_world[0].z,
            )
            packet["joints"].append(measure_joint(name, xyz(world[elbow]), xyz(world[wrist]), palm))
    return packet


def main() -> None:
    for limits in JOINT_RANGES.values():
        bend_percent(0.0, limits)
    for ranges in FINGER_CURL_RANGES.values():
        for limits in ranges.values():
            bend_percent(0.0, limits)
    if SHOW_WINDOW:
        japanese_font()
    folder = Path(__file__).resolve().parent
    for model in (MODEL_PATH, HAND_MODEL_PATH):
        if not (folder / model).is_file():
            raise FileNotFoundError(f"推定モデルがありません: {folder / model}")

    with ExitStack() as stack:
        sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        landmarker = stack.enter_context(vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_buffer=(folder / MODEL_PATH).read_bytes()),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
            )
        ))
        handmarker = stack.enter_context(vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_buffer=(folder / HAND_MODEL_PATH).read_bytes()),
                running_mode=vision.RunningMode.VIDEO, num_hands=2,
            )
        ))
        cap = cv2.VideoCapture(CAMERA_INDEX)
        stack.callback(cap.release)
        stack.callback(cv2.destroyAllWindows)
        if not cap.isOpened():
            raise RuntimeError(f"カメラ {CAMERA_INDEX} を開けません。CAMERA_INDEX を確認してください。")

        start = time.monotonic()
        last_ts = -1
        sent = 0
        fps_t = start
        fps = 0.0
        detection_stats = HandDetectionStats()
        print(f"[{CAM_NAME}] Unityへ送信開始 -> {TARGET_IP}:{TARGET_PORT} (Esc / Ctrl+Cで終了)")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("カメラのフレームを取得できません。")
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts = max(last_ts + 1, int((time.monotonic() - start) * 1000))
                last_ts = ts

                result = landmarker.detect_for_video(image, ts)
                hand_result = handmarker.detect_for_video(image, ts)
                h, w, _ = frame.shape
                packet = build_packet(result, hand_result, w, h)
                payload = json.dumps(packet, allow_nan=False, separators=(",", ":")).encode("utf-8")
                sock.sendto(payload, (TARGET_IP, TARGET_PORT))
                sent += 1

                now = time.monotonic()
                rates = detection_stats.update(now, packet["finger_hands"])
                if now - fps_t >= 2.0:
                    fps = sent / (now - fps_t)
                    valid_count = sum(j["valid"] for j in packet["joints"])
                    print(f"[{CAM_NAME}] 毎秒{fps:.1f}件送信, "
                          f"全身={'検出' if packet['tracked'] else '未検出'}, 有効関節={valid_count}/8")
                    sent = 0
                    fps_t = now

                if SHOW_WINDOW:
                    if result.pose_landmarks:
                        lm = result.pose_landmarks[0]
                        for a, b in CONNECTIONS:
                            drawable = all(math.isfinite(v) for i in (a, b) for v in (lm[i].x, lm[i].y))
                            if drawable and all(packet["world_pts"][i]["valid"] for i in (a, b)):
                                cv2.line(frame, (int(lm[a].x * w), int(lm[a].y * h)),
                                         (int(lm[b].x * w), int(lm[b].y * h)), (0, 255, 0), 3)
                    for hand in hand_result.hand_landmarks:
                        for a, b in HAND_CONNECTIONS:
                            if all(math.isfinite(v) for i in (a, b) for v in (hand[i].x, hand[i].y)):
                                cv2.line(frame, (int(hand[a].x * w), int(hand[a].y * h)),
                                         (int(hand[b].x * w), int(hand[b].y * h)), (0, 220, 255), 2)
                        for p in hand:
                            if math.isfinite(p.x) and math.isfinite(p.y):
                                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 3, (0, 0, 255), -1)
                    cv2.imshow(f"sender {CAM_NAME}", cv2.flip(frame, 1))
                    cv2.imshow("Pose and finger check", draw_status_panel(
                        packet["finger_hands"], rates, fps, packet["joints"], packet["tracked"],
                    ))
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
        except KeyboardInterrupt:
            print("\n送信を終了します。")



if __name__ == "__main__":
    main()