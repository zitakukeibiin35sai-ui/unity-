"""V1の角度計算・見えやすさ評価・カメラ選択。指の開閉とひねりは対象外。"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
from PIL import Image, ImageDraw
from mediapipe.tasks.python.components.containers.landmark import Landmark, NormalizedLandmark
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarkerResult
from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarkerResult

from legacy_pose_hand_sender import MAX_HAND_WRIST_DISTANCE, inner_angle, japanese_font, match_hands, xyz

# 【通常は変更しない】通信形式と関節名。班員のPCで別々に変えると受信できなくなる。
PROTOCOL = "pose_angles_v1"
# 【評価基準を調整する場合だけ】低くすると採用されやすいが、正確さが上がるわけではない。
# MIN_SCORE は選択用指標の下限、MIN_VISIBILITY は必要な各点の可視性の下限。
# 変更した場合は、このファイルをカメラPC・選択PCの全員へ同じ内容で配り直す。
MIN_SCORE = 0.15
MIN_VISIBILITY = 0.5
KINDS = ("shoulder_flexion", "shoulder_abduction", "elbow", "knee", "wrist")
JOINT_NAMES = tuple(f"{side}_{kind}" for side in ("left", "right") for kind in KINDS)
LABELS = {
    "shoulder_flexion": "肩・前後上げ",
    "shoulder_abduction": "肩・左右開き",
    "elbow": "肘",
    "knee": "膝",
    "wrist": "手首",
}
REASONS = {
    "pose_not_detected": "全身が未検出",
    "low_visibility": "点が隠れています",
    "out_of_frame": "必要な点が画面外",
    "non_finite_coordinates": "座標が無効",
    "coincident_points": "点が重なっています",
    "plane_unobservable": "この姿勢では平面角が不明",
    "body_frame_unavailable": "胴体の方向が不明",
    "hand_not_matched": "手との対応が不明",
    "low_score": "見えやすさ不足",
    "no_valid_camera": "有効なカメラがありません",
}
# 【％の基準を変更する場所】単位は度。例：肘150なら、曲げ角90度で60％。
# 角度そのものではなく％が変わる。肩は前・外が＋、後・内が－になる。
# 選択PCでも角度と％の整合性を検査するため、全PCで同じ値にする。
MAX_ANGLES = {
    "shoulder_flexion": 180.0, "shoulder_abduction": 180.0,
    "elbow": 150.0, "knee": 150.0, "wrist": 90.0,
}
# 以下は計算・通信・描画の共通処理。IPやカメラ台数はここではなく起動コマンドで指定する。
Vector = tuple[float, float, float]


@dataclass
class JointAngle:
    name: str
    valid: bool
    reason: str
    angle_deg: float = 0.0
    bend_percent: float = 0.0
    confidence: float = 0.0
    source_cam: str = ""
    sample_age_ms: float = 0.0


def subtract(a: Vector, b: Vector) -> Vector:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def cross(a: Vector, b: Vector) -> Vector:
    return (a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def unit(v: Vector) -> Vector:
    length = math.hypot(*v)
    if not math.isfinite(length):
        raise ValueError("non_finite_coordinates")
    if length < 1e-6:
        raise ValueError("coincident_points")
    return (v[0] / length, v[1] / length, v[2] / length)


def body_axes(world: Sequence[Landmark]) -> tuple[Vector, Vector, Vector]:
    right = unit(subtract(xyz(world[12]), xyz(world[11])))
    shoulder = tuple((a + b) / 2 for a, b in zip(xyz(world[11]), xyz(world[12])))
    hip = tuple((a + b) / 2 for a, b in zip(xyz(world[23]), xyz(world[24])))
    torso = (shoulder[0] - hip[0], shoulder[1] - hip[1], shoulder[2] - hip[2])
    along_right = dot(torso, right)
    up = unit((torso[0] - along_right * right[0],
               torso[1] - along_right * right[1],
               torso[2] - along_right * right[2]))
    forward = unit(cross(up, right))
    return right, up, forward


def projected_angle(arm: Vector, horizontal: Vector, up: Vector) -> tuple[float, float]:
    length = math.hypot(*arm)
    if length < 1e-6:
        raise ValueError("coincident_points")
    horizontal_part = dot(arm, horizontal)
    down_part = -dot(arm, up)
    ratio = math.hypot(horizontal_part, down_part) / length
    if ratio < 0.15:
        raise ValueError("plane_unobservable")
    if abs(horizontal_part) < 1e-8:
        horizontal_part = 0.0
    return math.degrees(math.atan2(horizontal_part, down_part)), min(1.0, ratio)


def point_problem(
    pose: Sequence[NormalizedLandmark], world: Sequence[Landmark], indices: Sequence[int],
) -> str:
    for i in indices:
        p = pose[i]
        if not all(math.isfinite(v) for v in (*xyz(p), *xyz(world[i]), p.visibility or 0.0)):
            return "non_finite_coordinates"
        if (p.visibility or 0.0) < MIN_VISIBILITY:
            return "low_visibility"
        if not (0.0 <= p.x <= 1.0 and 0.0 <= p.y <= 1.0):
            return "out_of_frame"
    return ""


def image_length(a: NormalizedLandmark, b: NormalizedLandmark, width: int, height: int) -> float:
    return math.hypot((a.x - b.x) * width, (a.y - b.y) * height)


def visibility(pose: Sequence[NormalizedLandmark], indices: Sequence[int]) -> float:
    return max(0.0, min(1.0, min(pose[i].visibility or 0.0 for i in indices)))


def limb_score(
    pose: Sequence[NormalizedLandmark], world: Sequence[Landmark],
    indices: tuple[int, int, int], width: int, height: int,
) -> float:
    a, b, c = indices
    size = min(1.0, min(image_length(pose[a], pose[b], width, height),
                        image_length(pose[b], pose[c], width, height)) / 40.0)
    directions = (unit(subtract(xyz(world[a]), xyz(world[b]))),
                  unit(subtract(xyz(world[c]), xyz(world[b]))))
    screen_facing = min(math.hypot(v[0], v[1]) for v in directions)
    return visibility(pose, indices) * size * screen_facing


def measured(name: str, angle: float, score: float) -> JointAngle:
    score = max(0.0, min(1.0, score))
    if score < MIN_SCORE:
        return JointAngle(name, False, "low_score", confidence=score)
    kind = name.removeprefix("left_").removeprefix("right_")
    percent = max(-100.0, min(100.0, angle / MAX_ANGLES[kind] * 100.0))
    return JointAngle(name, True, "", angle, percent, score)


def camera_angles(
    pose_result: PoseLandmarkerResult, hand_result: HandLandmarkerResult, width: int, height: int,
) -> list[JointAngle]:
    angles = {name: JointAngle(name, False, "pose_not_detected") for name in JOINT_NAMES}
    if not pose_result.pose_landmarks or not pose_result.pose_world_landmarks:
        return list(angles.values())
    pose, world = pose_result.pose_landmarks[0], pose_result.pose_world_landmarks[0]
    torso_indices = (11, 12, 23, 24)
    torso_problem = point_problem(pose, world, torso_indices)
    axes = None
    if not torso_problem:
        try:
            axes = body_axes(world)
        except ValueError:
            torso_problem = "body_frame_unavailable"
    matched = match_hands(pose, hand_result, width, height)
    for side, shoulder, elbow, wrist, hip, knee, ankle in (
        ("left", 11, 13, 15, 23, 25, 27), ("right", 12, 14, 16, 24, 26, 28),
    ):
        for kind, indices in (("elbow", (shoulder, elbow, wrist)), ("knee", (hip, knee, ankle))):
            name = f"{side}_{kind}"
            problem = point_problem(pose, world, indices)
            if problem:
                angles[name] = JointAngle(name, False, problem)
                continue
            try:
                a, b, c = (xyz(world[i]) for i in indices)
                angle = 180.0 - inner_angle(a, b, c)
                angles[name] = measured(name, angle, limb_score(pose, world, indices, width, height))
            except ValueError as error:
                angles[name] = JointAngle(name, False, str(error))

        for kind in ("shoulder_flexion", "shoulder_abduction"):
            name = f"{side}_{kind}"
            problem = torso_problem or point_problem(pose, world, (shoulder, elbow))
            if problem or axes is None:
                angles[name] = JointAngle(name, False, problem or "body_frame_unavailable")
                continue
            right, up, forward = axes
            outward = right if side == "right" else (-right[0], -right[1], -right[2])
            horizontal = forward if kind == "shoulder_flexion" else outward
            normal = right if kind == "shoulder_flexion" else forward
            try:
                angle, projection = projected_angle(
                    subtract(xyz(world[elbow]), xyz(world[shoulder])), horizontal, up,
                )
                size = min(1.0, image_length(pose[shoulder], pose[elbow], width, height) / 40.0)
                # 平面を正面から見られるカメラを優先。真横からの平面角は低評価。
                score = visibility(pose, (*torso_indices, elbow)) * size * abs(normal[2]) * projection
                angles[name] = measured(name, angle, score)
            except ValueError as error:
                angles[name] = JointAngle(name, False, str(error))

        name = f"{side}_wrist"
        problem = point_problem(pose, world, (elbow, wrist))
        if problem or side not in matched:
            angles[name] = JointAngle(name, False, problem or "hand_not_matched")
            continue
        index = matched[side]
        hand, hand_world = hand_result.hand_landmarks[index], hand_result.hand_world_landmarks[index]
        if not all(math.isfinite(v) for i in (0, 9) for v in (*xyz(hand[i]), *xyz(hand_world[i]))):
            angles[name] = JointAngle(name, False, "non_finite_coordinates")
            continue
        if not all(0 <= hand[i].x <= 1 and 0 <= hand[i].y <= 1 for i in (0, 9)):
            angles[name] = JointAngle(name, False, "out_of_frame")
            continue
        try:
            palm = subtract(xyz(hand_world[9]), xyz(hand_world[0]))
            origin = xyz(world[wrist])
            endpoint = (origin[0] + palm[0], origin[1] + palm[1], origin[2] + palm[2])
            angle = 180.0 - inner_angle(xyz(world[elbow]), origin, endpoint)
            distance = image_length(pose[wrist], hand[0], width, height) / math.hypot(width, height)
            hand_size = min(1.0, image_length(hand[0], hand[9], width, height) / 20.0)
            forearm = unit(subtract(origin, xyz(world[elbow])))
            palm_direction = unit(palm)
            facing = min(math.hypot(v[0], v[1]) for v in (forearm, palm_direction))
            score = visibility(pose, (elbow, wrist)) * hand_size * facing
            score *= max(0.0, 1.0 - distance / MAX_HAND_WRIST_DISTANCE)
            angles[name] = measured(name, angle, score)
        except ValueError as error:
            angles[name] = JointAngle(name, False, str(error))
    return list(angles.values())


def camera_packet(camera_id: str, session_id: str, seq: int, joints: Sequence[JointAngle]) -> dict:
    return {
        "protocol": PROTOCOL, "camera_id": camera_id, "session_id": session_id,
        "seq": seq, "t": time.time(), "joints": [asdict(joint) for joint in joints],
    }


def finite_number(value: object) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and -1e100 <= value <= 1e100 and math.isfinite(value))


def decode_camera_packet(data: bytes, allowed_cameras: Sequence[str]) -> tuple[str, str, int, list[JointAngle]]:
    try:
        packet = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"JSONを解釈できません: {error}") from error
    if not isinstance(packet, dict) or packet.get("protocol") != PROTOCOL:
        raise ValueError("V1カメラ用の通信形式ではありません")
    camera_id, session_id, seq = packet.get("camera_id"), packet.get("session_id"), packet.get("seq")
    if not isinstance(camera_id, str) or camera_id not in allowed_cameras:
        raise ValueError("未登録のカメラ名です")
    if not isinstance(session_id, str) or len(session_id) != 32 or any(c not in "0123456789abcdef" for c in session_id):
        raise ValueError("起動識別子が不正です")
    if type(seq) is not int or not 0 <= seq < 2**63 or not finite_number(packet.get("t")):
        raise ValueError("連番または時刻が不正です")
    items = packet.get("joints")
    if not isinstance(items, list) or len(items) != len(JOINT_NAMES):
        raise ValueError("左右10項目の角度が必要です")
    joints: list[JointAngle] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("関節データがオブジェクトではありません")
        name = item.get("name")
        if not isinstance(name, str) or name not in JOINT_NAMES or name in seen:
            raise ValueError("関節名が不正または重複しています")
        seen.add(name)
        if type(item.get("valid")) is not bool or not isinstance(item.get("reason"), str):
            raise ValueError("有効フラグまたは理由が不正です")
        angle, percent, score = item.get("angle_deg"), item.get("bend_percent"), item.get("confidence")
        if not all(finite_number(value) for value in (angle, percent, score)):
            raise ValueError("角度・割合・スコアが有限数ではありません")
        if not (-180 <= angle <= 180 and -100 <= percent <= 100 and 0 <= score <= 1):
            raise ValueError("角度・割合・スコアが範囲外です")
        kind = name.removeprefix("left_").removeprefix("right_")
        expected = max(-100.0, min(100.0, angle / MAX_ANGLES[kind] * 100.0))
        if item["valid"]:
            if score < MIN_SCORE or item["reason"] or (kind in ("elbow", "knee", "wrist") and angle < 0):
                raise ValueError("有効な関節の値が不整合です")
            if abs(percent - expected) > 1e-6:
                raise ValueError("角度と割合が一致しません")
        elif not item["reason"] or angle != 0 or percent != 0:
            raise ValueError("無効な関節には理由とゼロの数値欄が必要です")
        joints.append(JointAngle(name, item["valid"], item["reason"], angle, percent, score))
    return camera_id, session_id, seq, joints


@dataclass
class CameraState:
    session_id: str
    seq: int
    received_at: float
    joints: list[JointAngle]
    retired_sessions: deque[str] = field(default_factory=lambda: deque(maxlen=8))


class CameraSelector:
    def __init__(self, cameras: Sequence[str], timeout: float = 0.75) -> None:
        if not cameras or len(set(cameras)) != len(cameras) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("カメラ名は重複なしで指定し、タイムアウトは正の有限値にしてください")
        self.cameras = tuple(cameras)
        self.timeout = timeout
        self.states: dict[str, CameraState] = {}

    def ingest(self, data: bytes, now: float) -> bool:
        camera_id, session_id, seq, joints = decode_camera_packet(data, self.cameras)
        previous = self.states.get(camera_id)
        retired: deque[str] = deque(maxlen=8)
        if previous is not None:
            if session_id in previous.retired_sessions:
                return False
            if session_id == previous.session_id and seq <= previous.seq:
                return False
            retired = previous.retired_sessions.copy()
            if session_id != previous.session_id:
                retired.append(previous.session_id)
        self.states[camera_id] = CameraState(session_id, seq, now, joints, retired)
        return True

    def select(self, now: float) -> list[JointAngle]:
        selected: dict[str, JointAngle] = {}
        for camera_id in self.cameras:
            state = self.states.get(camera_id)
            if state is None:
                continue
            age = max(0.0, now - state.received_at)
            if age >= self.timeout:
                continue
            for joint in state.joints:
                score = joint.confidence * (1.0 - age / self.timeout)
                if not joint.valid or score < MIN_SCORE:
                    continue
                previous = selected.get(joint.name)
                if previous is None or score > previous.confidence:
                    selected[joint.name] = JointAngle(
                        joint.name, True, "", joint.angle_deg, joint.bend_percent,
                        score, camera_id, age * 1000.0,
                    )
        return [selected.get(name, JointAngle(name, False, "no_valid_camera")) for name in JOINT_NAMES]

    def camera_status(self, now: float) -> str:
        parts = []
        for camera in self.cameras:
            state = self.states.get(camera)
            label = "未受信" if state is None else (
                "途絶" if now - state.received_at >= self.timeout else f"{now - state.received_at:.2f}秒前"
            )
            parts.append(f"{camera}：{label}")
        return "　".join(parts)


def unity_packet(joints: Sequence[JointAngle]) -> dict:
    return {
        "schema_version": 2, "protocol": PROTOCOL, "cam": "FUSED", "t": time.time(),
        "tracked": any(joint.valid for joint in joints),
        "world_pts": [], "hands": [], "pts": [], "joints": [asdict(joint) for joint in joints],
    }


def encode_packet(packet: dict) -> bytes:
    return json.dumps(packet, allow_nan=False, separators=(",", ":")).encode("utf-8")


def draw_panel(joints: Sequence[JointAngle], title: str, status: str) -> np.ndarray:
    image = Image.new("RGB", (1100, 670), (25, 25, 25))
    draw = ImageDraw.Draw(image)
    font = japanese_font()
    draw.text((20, 12), title, font=font, fill="white")
    draw.text((20, 46), status, font=font, fill=(150, 210, 255))
    joint_map = {joint.name: joint for joint in joints}
    for column, (side, label) in enumerate((("left", "左"), ("right", "右"))):
        x = 20 + column * 550
        for row, kind in enumerate(KINDS):
            y = 95 + row * 95
            joint = joint_map[f"{side}_{kind}"]
            draw.text((x, y), f"{label}{LABELS[kind]}", font=font, fill="white")
            if not joint.valid:
                reason = REASONS.get(joint.reason, joint.reason)
                draw.text((x, y + 28), reason, font=font, fill=(255, 190, 60))
                continue
            source = f"採用 {joint.source_cam}　" if joint.source_cam else ""
            draw.text((x, y + 28), f"{joint.angle_deg:.1f}度 ／ {joint.bend_percent:.0f}％　"
                      f"{source}指標 {joint.confidence:.2f}", font=font, fill=(160, 220, 255))
            # 肩は負方向もあるため、中央が0％のバー。他は左端が0％。
            draw.rectangle((x, y + 62, x + 490, y + 74), fill=(65, 65, 65))
            if kind.startswith("shoulder"):
                end = x + 245 + round(245 * joint.bend_percent / 100)
                draw.rectangle((min(x + 245, end), y + 62, max(x + 245, end), y + 74),
                               fill=(80, 160, 240))
                draw.line((x + 245, y + 60, x + 245, y + 76), fill="white", width=2)
            elif joint.bend_percent > 0:
                draw.rectangle((x, y + 62, x + round(490 * joint.bend_percent / 100), y + 74),
                               fill=(80, 160, 240))
    draw.text((20, 580), "指標は正確さの確率ではありません。指の開閉・ひねりは取得しません。",
              font=font, fill=(255, 190, 60))
    draw.text((20, 612), "肩：前／外が＋、後／内が－。平面角を測れない姿勢では無効になります。",
              font=font, fill="white")
    draw.text((20, 640), "終了：画面で Esc またはターミナルで Ctrl+C", font=font, fill="white")
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def port_number(text: str) -> int:
    value = int(text)
    if not 1 <= value <= 65535:
        raise argparse.ArgumentTypeError("ポートは1〜65535にしてください")
    return value


def positive_number(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("正の有限値を指定してください")
    return value
