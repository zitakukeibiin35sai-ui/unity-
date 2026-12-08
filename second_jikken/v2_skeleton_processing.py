"""V2：体基準の骨方向・Tポーズ校正・固定長の骨格再構成。"""
from __future__ import annotations

import json
import logging
import math
import statistics
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarkerResult

from v1_angle_processing import (
    REASONS, body_axes, dot, finite_number, image_length, point_problem, subtract, unit, visibility,
)
from legacy_pose_hand_sender import inner_angle, japanese_font, xyz

PROTOCOL = "fixed_skeleton_v2"
PROBE_PROTOCOL = "v2_tpose_probe"
PROBE_LEASE_MS = 750
# 【全PCで同じ値にする】スコアは正確さの確率ではなく、見えやすさの目安。
MIN_SCORE = 0.15
CALIBRATION_SECONDS = 3.0
CALIBRATION_MIN_SAMPLES = 10
CALIBRATION_SCORE = 0.35
CALIBRATION_MAX_MAD_RATIO = 0.12
# 【Tポーズの角度条件を変更する場所・全カメラPCで統一】
# XYは体基準座標のZを除いた平面。XYと3Dの両方で合格したフレームだけを校正に使う。
# 許容する傾き・180°からの曲がりを10％増やした設定から、さらに5％増やした値。
TPOSE_ARM_XY_MAX_DEGREES = 23.1
TPOSE_ARM_3D_MAX_DEGREES = 34.65
TPOSE_JOINT_XY_MIN_DEGREES = 156.9
TPOSE_JOINT_3D_MIN_DEGREES = 145.35
TPOSE_LEG_XY_MAX_DEGREES = math.degrees(math.acos(0.8)) * 1.1 * 1.05
TPOSE_LEG_3D_MAX_DEGREES = 51.975
# 【変更しない】親が先に並ぶ骨の木。腰中心→肩中心→四肢を順に組み立てる。
NODES = (
    "hip_center", "shoulder_center", "left_hip", "right_hip", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
BONES = (
    ("torso", "hip_center", "shoulder_center"),
    ("left_hip_offset", "hip_center", "left_hip"),
    ("right_hip_offset", "hip_center", "right_hip"),
    ("left_shoulder_offset", "shoulder_center", "left_shoulder"),
    ("right_shoulder_offset", "shoulder_center", "right_shoulder"),
    ("left_upper_arm", "left_shoulder", "left_elbow"),
    ("right_upper_arm", "right_shoulder", "right_elbow"),
    ("left_forearm", "left_elbow", "left_wrist"),
    ("right_forearm", "right_elbow", "right_wrist"),
    ("left_thigh", "left_hip", "left_knee"),
    ("right_thigh", "right_hip", "right_knee"),
    ("left_shin", "left_knee", "left_ankle"),
    ("right_shin", "right_knee", "right_ankle"),
)
LANDMARKS = {
    "left_hip": 23, "right_hip": 24, "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14, "left_wrist": 15, "right_wrist": 16,
    "left_knee": 25, "right_knee": 26, "left_ankle": 27, "right_ankle": 28,
}
LABELS = (
    "胴体", "左腰幅", "右腰幅", "左肩幅", "右肩幅", "左上腕", "右上腕",
    "左前腕", "右前腕", "左太もも", "右太もも", "左すね", "右すね",
)
Vector = tuple[float, float, float]


@dataclass
class BoneObservation:
    name: str
    valid: bool = False
    reason: str = "no_valid_camera"
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    length: float = 0.0
    confidence: float = 0.0
    source_cam: str = ""
    sample_age_ms: float = 0.0
    sample_key: tuple[str, str, int] = field(default=("", "", -1), repr=False)


def observation_data(bone: BoneObservation) -> dict:
    result = asdict(bone)
    del result["sample_key"]
    return result


@dataclass
class TposeChecks:
    xy: list[str] = field(default_factory=list)
    spatial: list[str] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)

    def comparison_lines(self, rtmpose_xy: list[str]) -> list[str]:
        def describe(label: str, issues: list[str], unavailable: list[str]) -> str:
            if unavailable:
                return f"{label}: 判定不可 / {' / '.join(unavailable)}"
            return f"{label}: 不合格 / {' / '.join(issues)}" if issues else f"{label}: 合格"

        return [
            describe("MediaPipe XY", self.xy, self.unavailable),
            (f"RTMPose XY: {rtmpose_xy[0]}" if rtmpose_xy and rtmpose_xy[0].startswith("判定不可")
             else describe("RTMPose XY", rtmpose_xy, [])),
            describe("MediaPipe 3D", self.spatial, self.unavailable),
        ]


def t_pose_issues(points: dict[str, Vector], checks: TposeChecks | None = None, *,
                  xy_only: bool = False) -> list[str]:
    issues: list[str] = []

    def xy_unit(vector: Vector) -> Vector | None:
        try:
            return unit((vector[0], vector[1], 0.0))
        except ValueError:
            return None

    def direction_angles(vector: Vector, axis: int, sign: int) -> tuple[float, float | None]:
        direction = unit(vector)
        xy = xy_unit(vector)
        angle = math.degrees(math.acos(max(-1.0, min(1.0, sign * direction[axis]))))
        xy_angle = math.degrees(math.acos(max(-1.0, min(1.0, sign * xy[axis])))) if xy else None
        return angle, xy_angle

    def report(label: str, angle: float, xy_angle: float | None, limit_3d: float,
               limit_xy: float, *, minimum: bool, dz: float) -> None:
        passes_3d = angle >= limit_3d if minimum else angle <= limit_3d
        xy_passes = xy_angle is not None and (xy_angle >= limit_xy if minimum else xy_angle <= limit_xy)
        comparison = "以上" if minimum else "以下"
        projected = f"{xy_angle:.1f}°" if xy_angle is not None else "不明"
        xy_detail = f"{label} {projected}({limit_xy:.1f}°{comparison})"
        if checks is not None:
            if not xy_passes:
                checks.xy.append(xy_detail)
            if not passes_3d:
                note = "・Z影響の可能性" if xy_passes else ""
                checks.spatial.append(f"{label} {angle:.1f}°({limit_3d:g}°{comparison}) ΔZ {dz:.3f}m{note}")
        if xy_only:
            if not xy_passes:
                issues.append(xy_detail)
            return
        if passes_3d and xy_passes:
            return
        failed = []
        if not passes_3d:
            failed.append("3D不合格")
        if not xy_passes:
            failed.append("XY比較不可" if xy_angle is None else "XY不合格")
        # XYだけでは合格する場合に限りZの影響を示す。推定誤りと実際の奥行きは区別できない。
        note = " → Z影響の可能性" if xy_passes and not passes_3d else ""
        issues.append(
            f"{label}: {'・'.join(failed)} / 3D {angle:.1f}°({limit_3d:g}°{comparison}) / "
            f"XY {projected}({limit_xy:.1f}°{comparison}) / |ΔZ| {dz:.3f}m{note}"
        )

    for side, sign, side_label in (("left", -1, "左"), ("right", 1, "右")):
        try:
            shoulder, elbow, wrist = (points[f"{side}_{part}"] for part in ("shoulder", "elbow", "wrist"))
            hip, knee, ankle = (points[f"{side}_{part}"] for part in ("hip", "knee", "ankle"))
            for label, a, b in (("上腕・横から", shoulder, elbow), ("前腕・横から", elbow, wrist)):
                vector = subtract(b, a)
                angle, xy_angle = direction_angles(vector, 0, sign)
                report(side_label + label, angle, xy_angle, TPOSE_ARM_3D_MAX_DEGREES,
                       TPOSE_ARM_XY_MAX_DEGREES, minimum=False, dz=abs(vector[2]))
            for label, a, b, c in (("肘内角", shoulder, elbow, wrist), ("膝内角", hip, knee, ankle)):
                angle = inner_angle(a, b, c)
                try:
                    xy_angle = inner_angle(*((p[0], p[1], 0.0) for p in (a, b, c)))
                except ValueError:
                    xy_angle = None
                report(side_label + label, angle, xy_angle, TPOSE_JOINT_3D_MIN_DEGREES,
                       TPOSE_JOINT_XY_MIN_DEGREES, minimum=True,
                       dz=max(abs(a[2] - b[2]), abs(c[2] - b[2])))
            for label, a, b in (("太もも・下から", hip, knee), ("すね・下から", knee, ankle)):
                vector = subtract(b, a)
                angle, xy_angle = direction_angles(vector, 1, -1)
                report(side_label + label, angle, xy_angle, TPOSE_LEG_3D_MAX_DEGREES,
                       TPOSE_LEG_XY_MAX_DEGREES, minimum=False, dz=abs(vector[2]))
        except ValueError as error:
            detail = f"{side_label}側: Tポーズの座標計算不可 ({error})"
            issues.append(detail)
            if checks is not None:
                checks.unavailable.append(detail)
    return issues


def is_t_pose(points: dict[str, Vector]) -> bool:
    return not t_pose_issues(points)


def camera_observations(result: PoseLandmarkerResult, width: int, height: int,
                        checks: TposeChecks | None = None) -> tuple[list[BoneObservation], bool, list[str]]:
    def invalid(reason: str) -> tuple[list[BoneObservation], bool, list[str]]:
        issues = [REASONS.get(reason, reason)]
        if checks is not None:
            checks.unavailable.extend(issues)
        return ([BoneObservation(name, reason=reason) for name, _, _ in BONES], False,
                issues)
    if not result.pose_landmarks or not result.pose_world_landmarks:
        return invalid("pose_not_detected")
    pose, world = result.pose_landmarks[0], result.pose_world_landmarks[0]
    torso_indices = (11, 12, 23, 24)
    problem = point_problem(pose, world, torso_indices)
    if problem:
        return invalid("body_frame_unavailable")
    try:
        axes = body_axes(world)
    except ValueError:
        return invalid("body_frame_unavailable")
    origin = tuple((a + b) / 2 for a, b in zip(xyz(world[23]), xyz(world[24])))
    points: dict[str, Vector] = {"hip_center": (0.0, 0.0, 0.0)}
    for name, i in LANDMARKS.items():
        relative = subtract(xyz(world[i]), (origin[0], origin[1], origin[2]))
        points[name] = (dot(relative, axes[0]), dot(relative, axes[1]), dot(relative, axes[2]))
    points["shoulder_center"] = tuple(
        (points["left_shoulder"][i] + points["right_shoulder"][i]) / 2 for i in range(3)
    )
    frame_size = min(1.0, image_length(pose[11], pose[12], width, height) / 40.0)
    observations = []
    for name, parent, child in BONES:
        needed = set(torso_indices)
        for node in (parent, child):
            if node in LANDMARKS:
                needed.add(LANDMARKS[node])
        problem = point_problem(pose, world, tuple(needed))
        if problem:
            observations.append(BoneObservation(name, reason=problem))
            continue
        try:
            vector = subtract(points[child], points[parent])
            length = math.hypot(*vector)
            direction = unit(vector)
            # 体基準を求められても、その骨が奥行き方向なら方向の信頼度を下げる。
            camera_vector = tuple(sum(direction[i] * axes[i][j] for i in range(3)) for j in range(3))
            facing = math.hypot(camera_vector[0], camera_vector[1])
            # neededに肩・腰も含むので、可視性は一度だけ評価する。
            score = frame_size * visibility(pose, tuple(needed)) * facing
            if parent in LANDMARKS and child in LANDMARKS:
                score *= min(1.0, image_length(
                    pose[LANDMARKS[parent]], pose[LANDMARKS[child]], width, height,
                ) / 40.0)
            if not 0.01 <= length <= 2.5:
                observations.append(BoneObservation(name, reason="implausible_length"))
            elif score < MIN_SCORE:
                observations.append(BoneObservation(name, reason="low_score"))
            else:
                observations.append(BoneObservation(name, True, "", *direction, length, score))
        except ValueError as error:
            observations.append(BoneObservation(name, reason=str(error)))
    issues: list[str] = []
    for node, index in LANDMARKS.items():
        problem = point_problem(pose, world, (index,))
        if problem:
            side, part = node.split("_", 1)
            label = ("左" if side == "left" else "右") + {
                "hip": "腰", "shoulder": "肩", "elbow": "肘", "wrist": "手首", "knee": "膝", "ankle": "足首",
            }[part]
            issues.append(f"{label}の点: {REASONS.get(problem, problem)}（Z影響は判定できません）")
    if not issues:
        issues = t_pose_issues(points, checks)
    elif checks is not None:
        checks.unavailable.extend(issues)
    return observations, not issues, issues


def camera_packet(camera: str, session: str, seq: int, bones: list[BoneObservation], t_pose: bool,
                  t_pose_issues: list[str] | None = None, probe: dict | None = None) -> dict:
    packet: dict = {
        "protocol": PROTOCOL, "camera_id": camera, "session_id": session, "seq": seq,
        "t": time.time(), "t_pose": t_pose, "bones": [observation_data(bone) for bone in bones],
    }
    if t_pose_issues is not None:
        packet["t_pose_issues"] = t_pose_issues
    if probe is not None:
        packet["calibration_probe"] = probe
    return packet


def valid_token(value: object) -> bool:
    return isinstance(value, str) and len(value) == 32 and all(c in "0123456789abcdef" for c in value)


def decode_camera_frame(data: bytes, cameras: tuple[str, ...]
                        ) -> tuple[str, str, int, list[BoneObservation], bool, list[str], dict | None]:
    try:
        packet = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"JSONが不正: {error}") from error
    if not isinstance(packet, dict) or packet.get("protocol") != PROTOCOL:
        raise ValueError("V2のカメラパケットではありません")
    camera, session, seq = packet.get("camera_id"), packet.get("session_id"), packet.get("seq")
    if not isinstance(camera, str) or camera not in cameras:
        raise ValueError("未登録のカメラ名")
    if not isinstance(session, str) or not valid_token(session):
        raise ValueError("起動識別子が不正")
    if type(seq) is not int or not 0 <= seq < 2**63 or not finite_number(packet.get("t")):
        raise ValueError("連番または時刻が不正")
    if type(packet.get("t_pose")) is not bool:
        raise ValueError("Tポーズ判定が不正")
    # 旧カメラには診断欄がないため受信を維持し、未対応と明示する。
    issues = packet.get("t_pose_issues", [])
    if (not isinstance(issues, list) or len(issues) > 24
            or any(not isinstance(issue, str) or not 1 <= len(issue) <= 200
                   or any(ord(c) < 32 for c in issue) for issue in issues)
            or (packet["t_pose"] and issues)):
        raise ValueError("Tポーズ診断が不正")
    probe = packet.get("calibration_probe")
    if probe is not None and (not isinstance(probe, dict) or (probe and (
            not valid_token(probe.get("token")) or not isinstance(probe.get("lines"), list)
            or len(probe["lines"]) != 3
            or any(not isinstance(line, str) or not 1 <= len(line) <= 1500
                   or any(ord(c) < 32 for c in line) for line in probe["lines"])))):
        raise ValueError("校正比較診断が不正")
    items = packet.get("bones")
    if not isinstance(items, list) or len(items) != len(BONES):
        raise ValueError("13本の骨情報が必要")
    names = {name for name, _, _ in BONES}
    bones = []
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or item["name"] not in names:
            raise ValueError("骨名が不正・重複")
        names.remove(item["name"])
        if type(item.get("valid")) is not bool or not isinstance(item.get("reason"), str):
            raise ValueError("有効フラグ・理由が不正")
        values = [item.get(key) for key in ("dx", "dy", "dz", "length", "confidence")]
        if not all(finite_number(value) for value in values):
            raise ValueError("骨データが有限数ではない")
        dx, dy, dz, length, score = values
        if not 0 <= score <= 1:
            raise ValueError("スコアが範囲外")
        if item["valid"]:
            if (item["reason"] or not 0.01 <= length <= 2.5 or score < MIN_SCORE
                    or abs(math.hypot(dx, dy, dz) - 1.0) > 1e-5):
                raise ValueError("有効な骨の長さ・方向・スコアが不正")
        elif not item["reason"] or any(values):
            raise ValueError("無効な骨には理由とゼロの数値欄が必要")
        bones.append(BoneObservation(item["name"], item["valid"], item["reason"], dx, dy, dz, length, score))
    return camera, session, seq, bones, packet["t_pose"], issues, probe


def decode_packet(data: bytes, cameras: tuple[str, ...]) -> tuple[str, str, int, list[BoneObservation], bool, list[str]]:
    camera, session, seq, bones, t_pose, issues, _ = decode_camera_frame(data, cameras)
    return camera, session, seq, bones, t_pose, issues


@dataclass
class CameraState:
    session: str
    seq: int
    received_at: float
    bones: list[BoneObservation]
    t_pose: bool
    retired: deque[str] = field(default_factory=lambda: deque(maxlen=8))
    t_pose_issues: list[str] = field(default_factory=list)
    probe: dict | None = None


class SkeletonSelector:
    def __init__(self, cameras: list[str], timeout: float = 0.75) -> None:
        if not cameras or len(set(cameras)) != len(cameras) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("カメラ名または期限が不正")
        self.cameras = tuple(cameras)
        self.timeout = timeout
        self.states: dict[str, CameraState] = {}

    def ingest(self, data: bytes, now: float, calibration: TposeCalibration | None = None) -> CameraState | None:
        camera, session, seq, bones, t_pose, issues, probe = decode_camera_frame(data, self.cameras)
        previous = self.states.get(camera)
        retired: deque[str] = deque(maxlen=8)
        if previous:
            if session in previous.retired or (session == previous.session and seq <= previous.seq):
                return None
            retired = previous.retired.copy()
            if session != previous.session:
                retired.append(previous.session)
        state = CameraState(session, seq, now, bones, t_pose, retired, issues, probe)
        self.states[camera] = state
        if calibration is not None:
            calibration.add_received(camera, state)
        return state

    def select(self, now: float, calibration: bool = False, since: float | None = None) -> list[BoneObservation]:
        chosen: dict[str, BoneObservation] = {}
        for camera in self.cameras:
            state = self.states.get(camera)
            if (state is None or (calibration and not state.t_pose)
                    or (since is not None and state.received_at < since)):
                continue
            age = max(0.0, now - state.received_at)
            if age >= self.timeout:
                continue
            for bone in state.bones:
                score = bone.confidence * (1.0 - age / self.timeout)
                if not bone.valid or score < MIN_SCORE:
                    continue
                if bone.name not in chosen or score > chosen[bone.name].confidence:
                    chosen[bone.name] = BoneObservation(
                        bone.name, True, "", bone.dx, bone.dy, bone.dz, bone.length, score,
                        camera, age * 1000, (camera, state.session, state.seq),
                    )
        return [chosen.get(name, BoneObservation(name)) for name, _, _ in BONES]


def validate_lengths(lengths: object) -> dict[str, float]:
    if not isinstance(lengths, dict) or set(lengths) != {name for name, _, _ in BONES}:
        raise ValueError("校正ファイルの骨名が不正")
    result = {}
    for name, value in lengths.items():
        if not finite_number(value) or not 0.01 <= value <= 2.5:
            raise ValueError(f"校正された長さが不正: {name}")
        result[name] = float(value)
    return result


class TposeCalibration:
    def __init__(self, duration: float = CALIBRATION_SECONDS) -> None:
        if not math.isfinite(duration) or duration < CALIBRATION_SECONDS:
            raise ValueError(f"校正時間は{CALIBRATION_SECONDS:g}秒以上の有限値にしてください")
        self.duration = duration
        self.started_at: float | None = None
        self.samples: dict[str, list[float]] = {}
        self.seen: dict[str, set[tuple[str, str, int]]] = {}
        self.diagnostics: dict[str, tuple[str, float, str]] = {}
        self.pose_issues: dict[str, list[str]] = {}
        self.token = ""
        self.compared_cameras: set[str] = set()

    def start(self, now: float) -> None:
        self.started_at = now
        self.samples = {name: [] for name, _, _ in BONES}
        self.seen = {name: set() for name, _, _ in BONES}
        self.diagnostics = {name: ("", 0.0, "waiting") for name, _, _ in BONES}
        self.pose_issues = {}
        self.token = uuid.uuid4().hex
        self.compared_cameras = set()

    def probe_reply(self, state: CameraState) -> dict | None:
        if state.probe is None:
            return None
        remaining = 0.0 if self.started_at is None else self.started_at + self.duration - state.received_at
        lease_ms = max(0, min(PROBE_LEASE_MS, int(remaining * 1000)))
        return {"protocol": PROBE_PROTOCOL, "session_id": state.session, "seq": state.seq,
                "lease_ms": lease_ms, "token": self.token if lease_ms else None}

    def add_received(self, camera: str, state: CameraState) -> None:
        # 表示用の最良カメラ選択とは分離し、受理した各フレームを到着時に収集する。
        if self.started_at is None or not self.started_at <= state.received_at < self.started_at + self.duration:
            return
        if state.probe and state.probe["token"] == self.token:
            self.compared_cameras.add(camera)
            logging.info("校正比較 %s frame=%d | %s", camera, state.seq, " | ".join(state.probe["lines"]))
        self.pose_issues[camera] = state.t_pose_issues or (
            [] if state.t_pose else ["Tポーズ未認識：診断未対応のカメラです。最新版へ更新してください"])
        for bone in state.bones:
            reason = ("not_t_pose" if not state.t_pose else bone.reason if not bone.valid else
                      "low_calibration_score" if bone.confidence < CALIBRATION_SCORE else "")
            self.diagnostics[bone.name] = (camera, bone.confidence, reason)
        if state.t_pose:
            observations = [
                BoneObservation(
                    bone.name, bone.valid, bone.reason, bone.dx, bone.dy, bone.dz,
                    bone.length, bone.confidence, camera, 0.0, (camera, state.session, state.seq),
                ) for bone in state.bones
            ]
            self.add(observations)

    def add(self, bones: list[BoneObservation]) -> None:
        if self.started_at is None:
            raise ValueError("校正が開始されていません")
        for bone in bones:
            if bone.valid and bone.confidence >= CALIBRATION_SCORE and bone.sample_key not in self.seen[bone.name]:
                self.seen[bone.name].add(bone.sample_key)
                self.samples[bone.name].append(bone.length)

    def finish(self, now: float) -> dict[str, float]:
        if self.started_at is None or now - self.started_at < self.duration:
            raise ValueError(f"校正には{self.duration:g}秒以上必要")
        lengths = {}
        for name, samples in self.samples.items():
            if len(samples) < CALIBRATION_MIN_SAMPLES:
                label = LABELS[[bone[0] for bone in BONES].index(name)]
                raise ValueError(f"{label}({name}): 有効データ{len(samples)}/{CALIBRATION_MIN_SAMPLES}件。収集欄の指標・除外理由を確認してください")
            median = statistics.median(samples)
            mad = statistics.median(abs(value - median) for value in samples)
            if mad / median > CALIBRATION_MAX_MAD_RATIO:
                raise ValueError(f"{name}: 推定長が不安定。静止して再校正してください")
            lengths[name] = median
        return validate_lengths(lengths)


def save_calibration(path: Path, lengths: dict[str, float]) -> None:
    payload = {"protocol": PROTOCOL, "coordinate_space": "body_relative", "lengths": validate_lengths(lengths)}
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_calibration(path: Path) -> dict[str, float]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"校正ファイルのJSONが不正: {error}") from error
    if not isinstance(payload, dict) or payload.get("protocol") != PROTOCOL or payload.get("coordinate_space") != "body_relative":
        raise ValueError("V2体基準の校正ファイルではありません")
    return validate_lengths(payload.get("lengths"))


def skeleton_packet(bones: list[BoneObservation], lengths: dict[str, float] | None, session: str, seq: int,
                    status: str = "") -> dict:
    points = {name: {
        "name": name, "x": 0.0, "y": 0.0, "z": 0.0, "valid": False,
        "reason": "not_calibrated", "source_cam": "", "confidence": 0.0,
    } for name in NODES}
    output_bones = []
    selected = {bone.name: bone for bone in bones}
    if lengths is not None:
        validate_lengths(lengths)
        points["hip_center"].update(valid=True, reason="", confidence=1.0)
    for name, parent, child in BONES:
        observation = selected[name]
        valid = lengths is not None and observation.valid and points[parent]["valid"]
        reason = "" if valid else ("not_calibrated" if lengths is None else
                                   observation.reason if not observation.valid else "parent_unavailable")
        if valid:
            length = lengths[name]
            position = points[parent]
            points[child].update(
                x=position["x"] + observation.dx * length,
                y=position["y"] + observation.dy * length,
                z=position["z"] + observation.dz * length,
                valid=True, reason="", source_cam=observation.source_cam,
                confidence=min(position["confidence"], observation.confidence),
            )
        else:
            points[child]["reason"] = reason
        output_bones.append({
            "name": name, "parent": NODES.index(parent), "child": NODES.index(child),
            "valid": valid, "reason": reason, "length": lengths[name] if lengths else 0.0,
            "source_cam": observation.source_cam if valid else "",
            "confidence": points[child]["confidence"], "sample_age_ms": observation.sample_age_ms if valid else 0.0,
        })
    return {
        "protocol": PROTOCOL, "schema_version": 3, "session_id": session, "seq": seq, "t": time.time(),
        "coordinate_space": "body_relative", "calibrated": lengths is not None,
        "tracked": any(bone["valid"] for bone in output_bones), "status": status,
        "points": list(points.values()), "bones": output_bones,
    }


def t_pose_display_lines(camera_issues: dict[str, list[str]], font: ImageFont.FreeTypeFont,
                         width: int) -> list[str]:
    lines = []
    for camera, issues in camera_issues.items():
        ordered = sorted(issues, key=lambda issue: not issue.endswith("Z影響の可能性"))
        texts = [f"カメラ {camera}：Tポーズ合格"] if not issues else [
            f"カメラ {camera}：{issue}" for issue in ordered[:3]
        ]
        if len(issues) > 3:
            texts.append(f"カメラ {camera}：ほか{len(issues) - 3}件の不合格条件はターミナルに表示")
        for text in texts:
            line = ""
            for character in text:
                if line and font.getlength(line + character) > width:
                    lines.append(line)
                    line = ""
                line += character
            lines.append(line)
    if lines:
        lines.append("XYは体基準平面です。Z影響の可能性は、Zの推定誤りと断定するものではありません。")
    return lines


def draw_panel(packet: dict, status: str, calibration: TposeCalibration | None = None) -> np.ndarray:
    font = japanese_font()
    pose_lines = t_pose_display_lines(calibration.pose_issues, font, 1060) if calibration else []
    image = Image.new("RGB", (1100, 680 + 28 * len(pose_lines)), (25, 25, 25))
    draw = ImageDraw.Draw(image)
    draw.text((20, 10), "V2 固定長の3D骨格（腰中心・体基準）", font=font, fill="white")
    draw.text((20, 42), status[:75], font=font, fill=(255, 200, 80))
    reason_labels = {
        **REASONS, "not_calibrated": "未校正・校正中",
        "parent_unavailable": "つながる親の骨が無効", "implausible_length": "推定長が範囲外",
        "waiting": "受信待ち", "not_t_pose": "Tポーズ未認識",
        "low_calibration_score": "校正指標不足",
    }
    show_calibration = calibration is not None and bool(calibration.samples)
    if show_calibration:
        draw.text((550, 78), "収集件数／必要数・直近の受信指標と判定", font=font, fill="white")
    for i, (label, bone) in enumerate(zip(LABELS, packet["bones"])):
        reason = reason_labels.get(bone["reason"], bone["reason"])
        text = f"{label}：{bone['length']:.3f}m　採用 {bone['source_cam']}　指標 {bone['confidence']:.2f}" if bone["valid"] else f"{label}：無効（{reason}）"
        draw.text((20, 110 + i * 34), text, font=font, fill=(150, 215, 255) if bone["valid"] else (200, 160, 100))
        if show_calibration and calibration is not None:
            name = bone["name"]
            camera, score, reason = calibration.diagnostics[name]
            count = len(calibration.samples[name])
            result = reason_labels.get(reason, reason) if reason else "収集可"
            detail = f"{count}/{CALIBRATION_MIN_SAMPLES}件　{camera or '－'} {score:.2f}　{result}"
            draw.text((550, 110 + i * 34), detail, font=font,
                      fill=(150, 215, 255) if count >= CALIBRATION_MIN_SAMPLES else (255, 200, 80))
    duration = calibration.duration if calibration is not None else CALIBRATION_SECONDS
    draw.text((20, 570), f"C：Tポーズ校正（{duration:g}秒静止）　P：人別データ管理　Esc：終了", font=font, fill="white")
    draw.text((20, 605), "校正した長さは推定値です。腰の移動・全身の回転・頭・指・ひねりは送りません。", font=font, fill="white")
    draw.text((20, 640), "隠れた骨は無効にします。長さ補正だけで方向や奥行きの誤りは直せません。", font=font, fill="white")
    for index, line in enumerate(pose_lines):
        draw.text((20, 680 + index * 28), line, font=font, fill=(255, 200, 80))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
