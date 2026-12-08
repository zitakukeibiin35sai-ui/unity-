"""RTMPoseの2D点を同期・三角測量し、独立したV2入力 RT3D として送る。"""
from __future__ import annotations

import argparse
import json
import logging
import math
import socket
import time
import uuid
from collections import deque
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python.components.containers.landmark import Landmark, NormalizedLandmark
from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarkerResult
from numpy.typing import NDArray

from pose_compare.run_pose_comparison import NAMES, RTMPose
from v1_angle_processing import encode_packet, finite_number, port_number, positive_number
from v2_skeleton_processing import LANDMARKS, camera_observations, camera_packet, valid_token

PROTOCOL = "rtmpose_multiview_2d"
SOURCE = "RT3D"
MAX_AGE = 0.5
MIN_RAY_ANGLE = math.radians(3)
BOARD_SIZE = (7, 5)
Array = NDArray[np.float64]


@dataclass(frozen=True)
class Camera:
    size: tuple[int, int]
    k: Array
    dist: Array
    r: Array
    t: Array

    @property
    def projection(self) -> Array:
        return np.column_stack((self.r, self.t))

    @property
    def center(self) -> Array:
        return -self.r.T @ self.t

    def project(self, point: Array) -> tuple[float, float]:
        camera_point = self.r @ point + self.t
        pixel, _ = cv2.projectPoints(camera_point, np.zeros(3), np.zeros(3), self.k, self.dist)
        x, y = pixel.ravel()
        return float(x), float(y)


def load_rig(path: Path) -> dict[str, Camera]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not 2 <= len(payload) <= 3:
        raise ValueError("カメラ校正には2〜3台分の設定が必要です")

    def array(item: dict, name: str, shape: tuple[int, ...]) -> Array:
        value = np.asarray(item[name], dtype=np.float64)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"{name}: 形状・有限値が不正です")
        return value

    cameras = {}
    for name, item in payload.items():
        try:
            size = item["size"]
            if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v < 1 for v in size):
                raise ValueError("sizeは[幅, 高さ]の正整数")
            k = array(item, "K", (3, 3))
            r = array(item, "R", (3, 3))
            t = array(item, "t", (3,))
            dist = np.asarray(item["dist"], dtype=np.float64)
            if (dist.ndim != 1 or dist.size not in (4, 5, 8, 12, 14) or not np.isfinite(dist).all()
                    or k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], (0, 0, 1))
                    or not np.allclose((k[0, 1], k[1, 0]), 0)
                    or not np.allclose(r @ r.T, np.eye(3), atol=1e-5)
                    or not math.isclose(float(np.linalg.det(r)), 1, abs_tol=1e-5)):
                raise ValueError("K・dist・RがOpenCVのピンホール校正形式ではありません")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"カメラ{name}: {error}") from error
        cameras[name] = Camera((size[0], size[1]), k, dist, r, t)
    if any(np.linalg.norm(a.center - b.center) < 0.01 for a, b in combinations(cameras.values(), 2)):
        raise ValueError("光学中心が近すぎます。tの単位はメートルです")
    return cameras


def charuco_board(square_m: float) -> cv2.aruco.CharucoBoard:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.CharucoBoard(BOARD_SIZE, square_m, square_m * 0.7, dictionary)


def calibrate(paths: list[Path], square_m: float, output: Path) -> None:
    if output.exists():
        raise ValueError(f"既存の校正を上書きしません: {output}")
    if not 2 <= len(paths) <= 3 or len({path.name for path in paths}) != len(paths):
        raise ValueError("A/B/Cなど、名前の異なるカメラフォルダーを2〜3個指定")
    board = charuco_board(square_m)
    detector = cv2.aruco.CharucoDetector(board)

    def corners(path: Path) -> tuple[tuple[int, int], Array | None, Array | None]:
        gray = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"画像を開けません: {path}")
        points, ids, _, _ = detector.detectBoard(gray)
        size = (gray.shape[1], gray.shape[0])
        if ids is None or len(ids) < 8 or board.checkCharucoCornersCollinear(ids):
            return size, None, None
        return size, board.getChessboardCorners()[ids.ravel()], points

    rig = {}
    for path in paths:
        size, common_object, common_image = corners(path / "common.png")
        if common_object is None or common_image is None:
            raise ValueError(f"{path}/common.png: 固定した共通ボードの角を8点以上検出できません")
        object_points, image_points = [], []
        for image_path in sorted((path / "intrinsic").glob("*.png")):
            image_size, points, pixels = corners(image_path)
            if image_size != size:
                raise ValueError(f"{image_path}: common.pngと解像度が異なります")
            if points is None or pixels is None:
                logging.warning("ボード未検出で除外: %s", image_path)
                continue
            object_points.append(points)
            image_points.append(pixels)
        if len(object_points) < 10:
            raise ValueError(f"{path}: ボードを異なる位置・傾きで撮った有効な画像が10枚以上必要です")
        rms, k, dist, _, _ = cv2.calibrateCamera(object_points, image_points, size, None, None)
        ok, rvec, tvec = cv2.solvePnP(common_object, common_image, k, dist)
        if not ok:
            raise ValueError(f"{path}: 共通ボードからカメラ姿勢を求められません")
        projected, _ = cv2.projectPoints(common_object, rvec, tvec, k, dist)
        residual = projected.reshape(-1, 2) - common_image.reshape(-1, 2)
        common_rms = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
        r, _ = cv2.Rodrigues(rvec)
        depths = (common_object @ r.T + tvec.ravel())[:, 2]
        if not (rms <= 2 and common_rms <= 2 and np.all(depths > 0)):
            raise ValueError(f"{path}: 校正品質が条件外（内部 {rms:.2f}px、共通ボード {common_rms:.2f}px）")
        logging.info("%s: 内部 %.2fpx / 共通ボード %.2fpx / %d枚", path.name, rms, common_rms, len(object_points))
        rig[path.name] = {"size": size, "K": k.tolist(), "dist": dist.ravel().tolist(),
                          "R": r.tolist(), "t": tvec.ravel().tolist()}
    centers = [-np.asarray(item["R"]).T @ np.asarray(item["t"]) for item in rig.values()]
    if any(np.linalg.norm(a - b) < 0.01 for a, b in combinations(centers, 2)):
        raise ValueError("光学中心が近すぎます。ボードの位置・向きとマスの実寸を確認してください")
    with output.open("x", encoding="utf-8") as file:
        json.dump(rig, file, indent=2, allow_nan=False)
    logging.info("カメラ校正を保存: %s", output)


Point2D = tuple[float, float]


@dataclass(frozen=True)
class Frame:
    camera: str
    session: str
    seq: int
    captured: float
    points: list[Point2D | None]


def decode_frame(data: bytes, cameras: dict[str, Camera], now: float) -> Frame:
    payload = json.loads(data)
    if not isinstance(payload, dict) or payload.get("protocol") != PROTOCOL:
        raise ValueError("RTMPoseの2Dパケットではありません")
    name, session, seq, captured = (payload.get(k) for k in ("camera", "session", "seq", "captured"))
    if not isinstance(name, str) or name not in cameras or not isinstance(session, str) or not valid_token(session):
        raise ValueError("未登録のカメラまたは起動識別子")
    if type(seq) is not int or seq < 0 or not finite_number(captured):
        raise ValueError("連番または撮影時刻が不正")
    if not -0.05 <= now - captured <= MAX_AGE:
        raise ValueError("撮影時刻が範囲外：PC時刻の同期と推論の遅延を確認")
    width, height = cameras[name].size
    if payload.get("size") != [width, height]:
        raise ValueError(f"{name}: 撮影解像度が校正と異なります（校正は {width}x{height}）")
    raw = payload.get("points")
    if not isinstance(raw, list) or len(raw) != len(NAMES):
        raise ValueError("2D関節は12点必要です")
    points = []
    for point in raw:
        if point is None:
            points.append(None)
        elif (isinstance(point, list) and len(point) == 2 and all(finite_number(v) for v in point)
              and 0 <= point[0] < width and 0 <= point[1] < height):
            points.append((float(point[0]), float(point[1])))
        else:
            raise ValueError("画像上の2D点が不正")
    return Frame(name, session, seq, float(captured), points)


class Synchronizer:
    def __init__(self, tolerance: float) -> None:
        self.tolerance = tolerance
        self.pending: dict[str, deque[Frame]] = {}
        self.last: dict[str, tuple[str, int, float]] = {}
        self.latest_output = -math.inf

    def add(self, frame: Frame, now: float) -> list[Frame]:
        previous = self.last.get(frame.camera)
        if previous is not None and (frame.captured <= previous[2]
                                     or (frame.session == previous[0] and frame.seq <= previous[1])):
            return []
        queue = self.pending.setdefault(frame.camera, deque(maxlen=32))
        if previous is not None and frame.session != previous[0]:
            queue.clear()
        self.last[frame.camera] = (frame.session, frame.seq, frame.captured)
        queue.append(frame)
        for candidates in self.pending.values():
            while candidates and now - candidates[0].captured > MAX_AGE:
                candidates.popleft()
        matches = []
        # Full group span, not individual distance from the triggering frame, limits the skew.
        for start in (candidate.captured for candidates in self.pending.values() for candidate in candidates
                      if frame.captured - self.tolerance <= candidate.captured <= frame.captured):
            group = [frame]
            for name, candidates in self.pending.items():
                if name == frame.camera:
                    continue
                nearby = [f for f in candidates if start <= f.captured <= start + self.tolerance]
                if nearby:
                    group.append(min(nearby, key=lambda f: abs(f.captured - frame.captured)))
            matches.append(group)
        matched = max(matches, key=lambda group: (
            len(group), -max(f.captured for f in group) + min(f.captured for f in group),
        ))
        if len(matched) < 2 or max(f.captured for f in matched) <= self.latest_output:
            return []
        self.latest_output = max(f.captured for f in matched)
        for used in matched:
            queue = self.pending[used.camera]
            while queue and queue[0].captured <= used.captured:
                queue.popleft()
        return matched


def triangulate(views: list[tuple[Camera, Point2D]], max_error: float) -> Array | None:
    if len(views) < 2:
        return None
    rows = []
    for camera, pixel in views:
        x, y = cv2.undistortPoints(np.array(pixel).reshape(1, 1, 2), camera.k, camera.dist).ravel()
        p = camera.projection
        rows.extend((x * p[2] - p[0], y * p[2] - p[1]))
    _, _, vectors = np.linalg.svd(rows)
    w = vectors[-1]
    if abs(w[3]) < 1e-9:
        return None
    point = w[:3] / w[3]
    if not np.isfinite(point).all():
        return None
    rays = []
    for camera, pixel in views:
        ray = point - camera.center
        depth = (camera.r @ point + camera.t)[2]
        if depth <= 0 or math.dist(camera.project(point), pixel) > max_error:
            return None
        rays.append(ray / np.linalg.norm(ray))
    if all(abs(float(a @ b)) > math.cos(MIN_RAY_ANGLE) for a, b in combinations(rays, 2)):
        return None
    return point


def reconstruct(frames: list[Frame], cameras: dict[str, Camera], reference: Camera,
                max_error: float) -> tuple[PoseLandmarkerResult, int]:
    pose = [NormalizedLandmark(x=0.0, y=0.0, z=0.0, visibility=0.0) for _ in range(33)]
    world = [Landmark(x=0.0, y=0.0, z=0.0) for _ in range(33)]
    count = 0
    for i, name in enumerate(NAMES):
        views = [(cameras[f.camera], pixel) for f in frames if (pixel := f.points[i]) is not None]
        point = triangulate(views, max_error)
        if point is None:
            continue
        x, y = reference.project(point)
        width, height = reference.size
        position = reference.r @ point + reference.t
        if position[2] <= 0 or not (0 <= x < width and 0 <= y < height):
            continue
        index = LANDMARKS[name]
        pose[index] = NormalizedLandmark(x=x / width, y=y / height, z=0.0, visibility=1.0)
        world[index] = Landmark(x=float(position[0]), y=float(position[1]), z=float(position[2]))
        count += 1
    return PoseLandmarkerResult([pose], [world], []), count


def send(args: argparse.Namespace) -> None:
    model = RTMPose()
    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise RuntimeError(f"カメラ {args.camera} を開けません")
        if args.width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        session = uuid.uuid4().hex
        previous_size = None
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            seq = 0
            next_log = 0.0
            while True:
                ok, image = cap.read()
                captured = time.time()
                if not ok:
                    raise RuntimeError("カメラ画像を取得できません")
                height, width = image.shape[:2]
                if previous_size != (width, height):
                    logging.info("%s: 実際の撮影解像度 %dx%d", args.name, width, height)
                    previous_size = (width, height)
                estimate = model.infer(image, round(captured * 1000))
                tick = time.monotonic()
                if tick >= next_log:
                    logging.info("%s: 人物検出 %d人（1人のフレームのみ使用）", args.name, estimate.people)
                    next_log = tick + 2
                sock.sendto(encode_packet({
                    "protocol": PROTOCOL, "camera": args.name, "session": session, "seq": seq,
                    "captured": captured, "size": [width, height],
                    "points": estimate.xy if estimate.people == 1 else [None] * len(NAMES),
                }), (args.host, args.port))
                seq += 1
    finally:
        cap.release()
        model.close()


def fuse(args: argparse.Namespace) -> None:
    cameras = load_rig(args.rig)
    if args.reference is not None and args.reference not in cameras:
        raise ValueError("基準カメラが校正ファイルにありません")
    reference = cameras[args.reference or next(iter(cameras))]
    sync = Synchronizer(args.sync_ms / 1000)
    session = uuid.uuid4().hex
    seq = 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("0.0.0.0", args.port))
        sock.settimeout(1.0)
        next_log = 0.0
        last_match = time.monotonic()
        warnings: dict[tuple[str, str], float] = {}
        logging.info("RTMPose %s UDP %d → V2 %s:%d（カメラ名 %s）",
                     ", ".join(cameras), args.port, args.host, args.v2_port, SOURCE)
        while True:
            try:
                data, address = sock.recvfrom(8192)
            except socket.timeout:
                logging.warning("RTMPoseの2D入力を待機中")
                continue
            tick = time.monotonic()
            now = time.time()
            try:
                frame = decode_frame(data, cameras, now)
            except (ValueError, UnicodeDecodeError) as error:
                key = (address[0], str(error))
                if tick >= warnings.get(key, 0.0):
                    logging.warning("%s の2Dデータを除外: %s", address, error)
                    warnings[key] = tick + 2
                continue
            matched = sync.add(frame, now)
            if not matched:
                if tick - last_match > 1 and tick >= next_log:
                    logging.warning("同期した2台分がありません。時刻同期・カメラ名・FPSを確認")
                    next_log = tick + 2
                continue
            last_match = tick
            result, count = reconstruct(matched, cameras, reference, args.reprojection_px)
            bones, t_pose, issues = camera_observations(result, *reference.size)
            if time.time() - min(f.captured for f in matched) > MAX_AGE:
                logging.warning("処理中に古くなった3Dサンプルを除外")
                continue
            sock.sendto(encode_packet(camera_packet(SOURCE, session, seq, bones, t_pose, issues)),
                        (args.host, args.v2_port))
            seq += 1
            if tick >= next_log:
                skew = max(f.captured for f in matched) - min(f.captured for f in matched)
                logging.info("RT3D %s 時刻差 %.1fms / 3D点 %d/12 / 有効骨 %d/13 / Tポーズ %s",
                             "+".join(f.camera for f in matched), skew * 1000, count,
                             sum(b.valid for b in bones), t_pose)
                next_log = tick + 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    camera = commands.add_parser("camera")
    camera.add_argument("--name", required=True)
    camera.add_argument("--host", required=True)
    camera.add_argument("--port", type=port_number, default=5010)
    camera.add_argument("--camera", type=int, default=0)
    camera.add_argument("--width", type=int)
    camera.add_argument("--height", type=int)
    bridge = commands.add_parser("fuse")
    bridge.add_argument("--rig", type=Path, required=True)
    bridge.add_argument("--reference")
    bridge.add_argument("--host", default="127.0.0.1")
    bridge.add_argument("--port", type=port_number, default=5010)
    bridge.add_argument("--v2-port", type=port_number, default=5008)
    bridge.add_argument("--sync-ms", type=positive_number, default=25.0)
    bridge.add_argument("--reprojection-px", type=positive_number, default=5.0)
    board = commands.add_parser("board")
    board.add_argument("--output", type=Path, required=True)
    calibration = commands.add_parser("calibrate")
    calibration.add_argument("--cameras", type=Path, nargs="+", required=True)
    calibration.add_argument("--square-m", type=positive_number, required=True)
    calibration.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        if args.command == "camera":
            if (args.camera < 0 or (args.width is None) != (args.height is None)
                    or (args.width is not None and min(args.width, args.height) < 1)):
                parser.error("カメラ番号は0以上。撮影幅と高さは正整数で両方指定")
            send(args)
        elif args.command == "fuse":
            if args.port == args.v2_port or args.sync_ms > 100:
                parser.error("入力とV2のポートは別、同期許容値は100ms以下")
            fuse(args)
        elif args.command == "board":
            board_image = charuco_board(1).generateImage((1500, 1100), marginSize=50, borderBits=1)
            ok, png = cv2.imencode(".png", board_image)
            if not ok:
                raise RuntimeError("ボード画像を書き出せません")
            with args.output.open("xb") as file:
                file.write(png.tobytes())
        else:
            calibrate(args.cameras, args.square_m, args.output)
    except (ValueError, OSError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"RTMPose試験モード: {error}\n")
    except KeyboardInterrupt:
        logging.info("RTMPose試験モードを終了")


if __name__ == "__main__":
    main()
