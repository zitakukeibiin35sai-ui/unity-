"""同じ録画フレームでMediaPipe・RTMPose・Depth Pro 2をCPU比較する。V2へは送信しない。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import logging
import math
import os
import statistics
import time
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
NAMES = tuple(f"{side}_{part}" for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
              for side in ("left", "right"))
MP_INDICES = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
COCO_INDICES = (5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
EDGES = ((0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7),
         (6, 7), (6, 8), (8, 10), (7, 9), (9, 11))
MODES = ("mediapipe", "rtmpose", "depth")
Array = NDArray[np.generic]


def font() -> ImageFont.FreeTypeFont:
    fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in ("meiryo.ttc", "YuGothM.ttc", "msgothic.ttc"):
        if (fonts / name).is_file():
            return ImageFont.truetype(str(fonts / name), 17)
    raise FileNotFoundError("日本語フォントがありません")


@dataclass
class Estimate:
    xy: list[tuple[float, float] | None] = field(default_factory=lambda: [None] * 12)
    scores: list[float | None] = field(default_factory=lambda: [None] * 12)
    joint_xyz_m: list[tuple[float, float, float] | None] = field(default_factory=lambda: [None] * 12)
    surface_xyz_m: list[tuple[float, float, float] | None] = field(default_factory=lambda: [None] * 12)
    depth_map: Array | None = None
    focal_px: float | None = None
    people: int = 0


class PoseModel(Protocol):
    def infer(self, frame: Array, timestamp_ms: int) -> Estimate: ...
    def close(self) -> None: ...


class MediaPipePose:
    def __init__(self) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

        model = ROOT.parent / "pose_landmarker_heavy.task"
        self.mp = mp
        self.model = PoseLandmarker.create_from_options(PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model.read_bytes()),
            running_mode=RunningMode.VIDEO, num_poses=1,
        ))

    def infer(self, frame: Array, timestamp_ms: int) -> Estimate:
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                              data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        pose = self.model.detect_for_video(image, timestamp_ms)
        result = Estimate(people=len(pose.pose_landmarks))
        if not pose.pose_landmarks:
            return result
        height, width = frame.shape[:2]
        for i, index in enumerate(MP_INDICES):
            point = pose.pose_landmarks[0][index]
            score = float(point.visibility or 0)
            result.scores[i] = score if math.isfinite(score) else None
            if (not all(math.isfinite(v) for v in (point.x, point.y, score)) or score < 0.5
                    or not 0 <= point.x <= 1 or not 0 <= point.y <= 1):
                continue
            result.xy[i] = (point.x * (width - 1), point.y * (height - 1))
            if pose.pose_world_landmarks:
                world = pose.pose_world_landmarks[0][index]
                xyz = (float(world.x), float(world.y), float(world.z))
                if all(math.isfinite(v) for v in xyz):
                    result.joint_xyz_m[i] = xyz
        return result

    def close(self) -> None:
        self.model.close()


class RTMPose:
    def __init__(self) -> None:
        from rtmlib import Body
        self.model = Body(mode="lightweight", to_openpose=False, backend="onnxruntime", device="cpu")

    def infer(self, frame: Array, timestamp_ms: int) -> Estimate:
        boxes = self.model.det_model(frame)
        if not len(boxes):
            return Estimate()
        keypoints, scores = self.model.pose_model(frame, bboxes=boxes)
        result = Estimate(people=len(keypoints))
        if not len(keypoints):
            return result
        # 1人試験用。複数人の場合は平均指標が最大の検出を選び、人数を結果に残す。
        person = int(np.argmax(np.mean(scores[:, COCO_INDICES], axis=1)))
        height, width = frame.shape[:2]
        for i, index in enumerate(COCO_INDICES):
            x, y = (float(v) for v in keypoints[person, index])
            score = float(scores[person, index])
            result.scores[i] = score if math.isfinite(score) else None
            if all(math.isfinite(v) for v in (x, y, score)) and score >= 0.5 and 0 <= x < width and 0 <= y < height:
                result.xy[i] = (x, y)
        return result

    def close(self) -> None:
        pass


def surface_points(depth: Array, xy: list[tuple[float, float] | None],
                   focal_px: float, width: int, height: int) -> list[tuple[float, float, float] | None]:
    if depth.shape != (height, width) or not math.isfinite(focal_px) or focal_px <= 0:
        raise ValueError("深度画像の形状または焦点距離が不正")
    points = []
    for point in xy:
        if point is None or not all(math.isfinite(v) for v in point):
            points.append(None)
            continue
        x, y = point
        if not 0 <= x < width or not 0 <= y < height:
            points.append(None)
            continue
        ix, iy = round(x), round(y)
        # 境界の単一画素ノイズを避ける小領域中央値。袖と背景をまたぐリスクは残る。
        patch = depth[max(0, iy - 1):min(height, iy + 2), max(0, ix - 1):min(width, ix + 2)]
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if not valid.size:
            points.append(None)
            continue
        z = float(np.median(valid))
        points.append(((x - (width - 1) / 2) * z / focal_px,
                       (y - (height - 1) / 2) * z / focal_px, z))
    return points


class DepthPose:
    def __init__(self, window: int, focal_px: float | None) -> None:
        import torch
        from depth_pro_2 import create_model_and_transforms

        torch.set_num_threads(min(8, os.cpu_count() or 1))
        self.model, self.transform = create_model_and_transforms(
            "depthpro2-s", device="cpu", precision=torch.float32,
        )
        self.stream = self.model.stream(window=window, f_px=focal_px, mode="unbuffered")

    def infer(self, frame: Array, pose: Estimate) -> Estimate:
        predictions = self.stream.step(self.transform(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        if len(predictions) != 1:
            raise RuntimeError("unbuffered深度ストリームが入力1フレームに対して1件返しません")
        prediction = predictions[0]
        if prediction["depth"] is None or prediction["focallength_px"] is None:
            raise RuntimeError("Depth Pro 2からメートル深度・焦点距離が得られません")
        depth = prediction["depth"].detach().cpu().numpy()
        focal = float(prediction["focallength_px"])
        height, width = frame.shape[:2]
        return Estimate(
            xy=pose.xy.copy(), scores=pose.scores.copy(), people=pose.people,
            joint_xyz_m=pose.joint_xyz_m.copy(),
            surface_xyz_m=surface_points(depth, pose.xy, focal, width, height),
            depth_map=depth, focal_px=focal,
        )

    def close(self) -> None:
        if self.stream.flush():
            raise RuntimeError("unbuffered深度ストリームに未対応の残りフレームがあります")


def resize_frame(frame: Array, max_width: int) -> Array:
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    return cv2.resize(frame, (max_width, max(1, round(height * max_width / width))))


def read_frames(video: Path, stride: int, limit: int, max_width: int, fps_override: float | None = None):
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"動画を開けません: {video}")
        fps = fps_override if fps_override is not None else capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("動画FPSが不明です。--fps で正しい値を指定してください")
        expected = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        index, selected = 0, 0
        while selected < limit:
            ok, frame = capture.read()
            if not ok:
                if math.isfinite(expected) and expected > 0 and index < round(expected):
                    raise ValueError(f"動画が途中で読み込めなくなりました: frame {index}/{round(expected)}")
                break
            if index % stride == 0:
                yield index, index / fps, resize_frame(frame, max_width), fps
                selected += 1
            index += 1
        if not selected:
            raise ValueError("動画からフレームを読み込めません")
    finally:
        capture.release()


def record_video(path: Path, camera: int, seconds: float) -> None:
    if path.exists():
        raise ValueError("録画先が既にあります。別名を指定してください")
    path.parent.mkdir(parents=True, exist_ok=True)
    cap, writer = cv2.VideoCapture(camera), None
    times: list[float] = []
    try:
        if not cap.isOpened():
            raise RuntimeError("カメラを開けません。V2など他のカメラ使用プログラムを終了してください")
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("カメラから画像を取得できません")
        height, width = frame.shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (width, height))
        if not writer.isOpened():
            raise RuntimeError("録画ファイルを作成できません")
        start = time.monotonic()
        while True:
            elapsed = time.monotonic() - start
            times.append(elapsed)
            writer.write(frame)
            preview = frame.copy()
            cv2.putText(preview, f"REC {elapsed:.1f}/{seconds:g}s  Esc: stop", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Pose comparison recording", preview)
            if cv2.waitKey(1) & 0xFF == 27 or elapsed >= seconds:
                break
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("録画中にカメラから画像を取得できなくなりました")
        if len(times) < 2 or times[-1] <= times[0]:
            raise RuntimeError("録画時間が短すぎます")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
    # AVIの固定FPSと実際の取得間隔を区別。自分の録画は実測平均FPSで解析する。
    path.with_suffix(".timing.json").write_text(json.dumps({
        "fps": (len(times) - 1) / (times[-1] - times[0]), "frames": len(times),
        "frame_times_s": times, "note": "AVI header is 30 FPS; use these capture timestamps for analysis",
    }, indent=2), encoding="utf-8")
    logging.info("録画保存: %s (%d frames)", path, len(times))


def draw_overlay(frame: Array, estimate: Estimate, title: str, duration: float, depth: bool = False) -> Array:
    image = frame.copy()
    if depth and estimate.depth_map is not None:
        values = estimate.depth_map
        valid = np.isfinite(values) & (values > 0)
        normalized = np.zeros(values.shape, dtype=np.uint8)
        if valid.any():
            # 全フレーム共通の0〜6m表示。フレームごとの自動色範囲で揺れを隠さない。
            normalized[valid] = np.clip(values[valid] / 6 * 255, 0, 255).astype(np.uint8)
        image = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
        image[~valid] = 0
    for a, b in EDGES:
        p, q = estimate.xy[a], estimate.xy[b]
        if p is not None and q is not None:
            cv2.line(image, tuple(round(v) for v in p), tuple(round(v) for v in q), (0, 255, 0), 2)
    for i, point in enumerate(estimate.xy):
        if point is not None:
            location = tuple(round(v) for v in point)
            cv2.circle(image, location, 3, (0, 255, 255), -1)
            cv2.putText(image, str(i), location, cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    header = np.zeros((62, image.shape[1], 3), dtype=np.uint8)
    canvas = Image.fromarray(header)
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 3), title, font=font(), fill="white")
    draw.text((8, 30), f"{duration * 1000:.0f} ms  /  検出点 {sum(p is not None for p in estimate.xy)}/12",
              font=font(), fill="white")
    return np.concatenate((np.asarray(canvas), image), axis=0)


def estimate_row(mode: str, index: int, timestamp: float, duration: float, estimate: Estimate) -> dict:
    return {
        "model": mode, "frame_index": index, "video_time_s": timestamp, "inference_seconds": duration,
        "people": estimate.people, "focal_px": estimate.focal_px,
        "points": [
            {"name": name, "xy_px": estimate.xy[i], "score": estimate.scores[i],
             "joint_xyz_m": estimate.joint_xyz_m[i], "surface_xyz_m": estimate.surface_xyz_m[i]}
            for i, name in enumerate(NAMES)
        ],
    }


def metrics(rows: list[dict], diagonal: float) -> list[dict]:
    output = []
    for mode in MODES:
        selected = [r for r in rows if r["model"] == mode]
        if not selected:
            continue
        motions = []
        for a, b in zip(selected, selected[1:]):
            for p, q in zip(a["points"], b["points"]):
                if p["xy_px"] is not None and q["xy_px"] is not None:
                    motions.append(math.dist(p["xy_px"], q["xy_px"]) / diagonal)
        timings = [r["inference_seconds"] for r in selected]
        depth_count = sum(p["surface_xyz_m"] is not None for r in selected for p in r["points"])
        output.append({
            "model": mode, "frames": len(selected),
            "point_detection_rate": sum(p["xy_px"] is not None for r in selected for p in r["points"]) / (12 * len(selected)),
            "surface_depth_rate": depth_count / (12 * len(selected)) if mode == "depth" else None,
            "mean_inference_ms": statistics.mean(timings) * 1000,
            "median_inference_ms": statistics.median(timings) * 1000,
            "inference_fps": len(timings) / sum(timings) if sum(timings) else None,
            "mean_2d_step_diagonal_ratio": statistics.mean(motions) if motions else None,
        })
    return output


def save_jpeg(path: Path, frame: Array) -> None:
    ok, encoded = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError(f"画像を書き出せません: {path.name}")
    encoded.tofile(path)


def write_3d_view(folder: Path, rows: list[dict], modes: list[str]) -> None:
    frames: dict[int, dict] = {}
    for row in rows:
        index, mode = row["frame_index"], row["model"]
        frame = frames.setdefault(index, {"index": index, "time": row["video_time_s"]})
        if mode == "mediapipe":
            frame[mode] = [p["joint_xyz_m"] for p in row["points"]]
        elif mode == "depth":
            points = [p["surface_xyz_m"] for p in row["points"]]
            left, right = points[6:8]
            frame[mode] = None
            if left is not None and right is not None:
                center = tuple((a + b) / 2 for a, b in zip(left, right))
                frame[mode] = [None if p is None else tuple(a - b for a, b in zip(p, center))
                               for p in points]
    data = json.dumps({"frames": list(frames.values()), "modes": modes, "edges": EDGES},
                      allow_nan=False, separators=(",", ":"))
    template = (ROOT / "view_3d.html").read_text(encoding="utf-8")
    (folder / "view_3d.html").write_text(template.replace("__POSE_DATA__", data), encoding="utf-8")


def write_report(folder: Path, summaries: list[dict], metadata: dict) -> None:
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    (folder / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False),
                                         encoding="utf-8")
    titles = {"mediapipe": "MediaPipe：人体3D関節推定",
              "rtmpose": "RTMPose：2Dのみ（Zなし）",
              "depth": "MediaPipe＋Depth Pro 2：服の表面深度"}
    cells = "".join(
        f"<tr><td>{html.escape(titles[r['model']])}</td><td>{r['point_detection_rate']:.1%}</td>"
        f"<td>{r['mean_inference_ms']:.1f}</td><td>{r['inference_fps']:.2f}</td></tr>"
        for r in summaries
    )
    (folder / "report.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>単眼姿勢比較</title>'
        '<style>body{font-family:sans-serif;max-width:1100px;margin:2em auto;background:#eee}'
        'td,th{padding:10px;border:1px solid #aaa}video{width:100%}</style>'
        '<h1>同じ録画による単眼姿勢比較</h1>'
        '<p><b>精度ランキングではありません。</b>正解座標がないため誤差cmは評価していません。'
        '検出率・揺れの小ささは正確さの保証になりません。</p>'
        '<p>Depth Pro 2の点は服の表面。MediaPipeの関節中心とは別物です。'
        'RTMPoseは2Dのみ。モデル間の指標0.5は同じ確率を意味しません。</p>'
        '<table><tr><th>方式</th><th>点の検出率</th><th>平均推論ms</th><th>推論FPS</th></tr>'
        f'{cells}</table><p>初期ロード・初回モデル取得は推論時間から除外。最初の推論は含みます。'
        'Depth欄の時間はMediaPipeと深度の合計です。書き出し・描画・動画読込は含みません。</p>'
        '<h2>元映像と3D骨格</h2><p><a href="view_3d.html">元映像と回転できる3D骨格を並べて開く</a></p>'
        '<h2>比較動画</h2><p><a href="comparison.avi">比較動画を開く（AVI対応プレイヤー）</a></p>'
        '<h2>Z座標の値を確認</h2><p><a href="points.csv">全点のCSV</a> / '
        '<a href="summary.csv">集計CSV</a> / <a href="metadata.json">実行条件</a></p>'
        '<p><img src="relative_z.svg" alt="腰中心からの相対Zの推移" style="max-width:100%"></p>'
        '<p>joint_*はMediaPipeの腰付近原点・カメラ向きの推定関節座標。'
        'surface_*はDepth Pro 2のカメラ原点・可視表面座標。両者のZを直接引き算しないでください。'
        'CSVにはそれぞれ腰中心を引いた相対Zも記録していますが、関節と表面の違いは残ります。</p>'
        '<p>mean_2d_step_diagonal_ratioはフレーム間の移動量（画像対角長で正規化）。'
        '静止区間以外は実際の動きも含むため、ノイズ量とは呼べません。</p>'
        f'<pre>{html.escape(json.dumps(metadata, ensure_ascii=False, indent=2))}</pre>', encoding="utf-8",
    )


def write_z_chart(folder: Path, rows: list[dict]) -> None:
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="720" viewBox="0 0 1000 720">',
             '<rect width="1000" height="720" fill="white"/>',
             '<g font-family="sans-serif" font-size="15" fill="black">',
             '<text x="20" y="24">Hip-relative Z (m): blue = estimated joint, orange = visible surface</text>']
    for chart, index in enumerate((4, 5, 10, 11)):
        left, top = 60 + (chart % 2) * 500, 60 + (chart // 2) * 330
        series = []
        for mode, source, color in (("mediapipe", "joint", "#147ac2"), ("depth", "surface", "#dc7816")):
            data = []
            # Depth-only runs still contain the MediaPipe baseline joint coordinates.
            actual_mode = mode if any(row["model"] == mode for row in rows) else "depth"
            for row in rows:
                if row["model"] != actual_mode:
                    continue
                points = row["points"]
                hips = [points[i][f"{source}_xyz_m"] for i in (6, 7)]
                point = points[index][f"{source}_xyz_m"]
                value = point[2] - (hips[0][2] + hips[1][2]) / 2 if point is not None and all(p is not None for p in hips) else None
                data.append((row["video_time_s"], value))
            if data:
                series.append((data, color))
        times = [t for data, _ in series for t, _ in data]
        values = [z for data, _ in series for _, z in data if z is not None]
        min_t, max_t = (min(times), max(times)) if times else (0, 1)
        amplitude = max([0.1, *(abs(z) * 1.1 for z in values)])
        parts.extend([
            f'<text x="{left}" y="{top}">{NAMES[index]} (camera-axis Z, not V2 body-frame)</text>',
            f'<rect x="{left}" y="{top + 20}" width="410" height="230" fill="#fafafa" stroke="#ccc"/>',
            f'<path d="M {left} {top + 135} h 410" stroke="#aaa"/>',
            f'<text x="{left - 45}" y="{top + 35}">{amplitude:.2f}</text>',
            f'<text x="{left - 45}" y="{top + 245}">-{amplitude:.2f}</text>',
            f'<text x="{left}" y="{top + 275}">{min_t:.2f}s</text>',
            f'<text x="{left + 355}" y="{top + 275}">{max_t:.2f}s</text>',
        ])
        for data, color in series:
            segment = []
            for t, z in [*data, (0, None)]:
                if z is None:
                    if segment:
                        parts.append(f'<polyline points="{" ".join(segment)}" fill="none" stroke="{color}" stroke-width="2"/>')
                        segment = []
                    continue
                x = left + 410 * (t - min_t) / max(max_t - min_t, 0.001)
                y = top + 135 - z / amplitude * 110
                segment.append(f"{x:.2f},{y:.2f}")
                parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2" fill="{color}"/>')
    parts.extend(['</g></svg>'])
    (folder / "relative_z.svg").write_text("".join(parts), encoding="utf-8")


def write_points_csv(folder: Path, rows: list[dict]) -> None:
    fields = ("model", "frame_index", "video_time_s", "name", "score", "x_px", "y_px",
              "joint_x_m", "joint_y_m", "joint_z_m", "joint_hip_relative_z_m",
              "surface_x_m", "surface_y_m", "surface_z_m", "surface_hip_relative_z_m")
    with (folder / "points.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            hip_z = {}
            for source in ("joint", "surface"):
                hips = [row["points"][i][f"{source}_xyz_m"] for i in (6, 7)]
                hip_z[source] = (hips[0][2] + hips[1][2]) / 2 if all(p is not None for p in hips) else None
            for point in row["points"]:
                record = {key: row[key] for key in ("model", "frame_index", "video_time_s")}
                record.update(name=point["name"], score=point["score"])
                xy = point["xy_px"] or (None, None)
                record.update(x_px=xy[0], y_px=xy[1])
                for source in ("joint", "surface"):
                    xyz = point[f"{source}_xyz_m"] or (None, None, None)
                    record.update({f"{source}_{axis}_m": value for axis, value in zip("xyz", xyz)})
                    record[f"{source}_hip_relative_z_m"] = (
                        xyz[2] - hip_z[source] if xyz[2] is not None and hip_z[source] is not None else None
                    )
                writer.writerow(record)


def run_comparison(video: Path, output: Path, modes: list[str], stride: int = 5, limit: int = 30,
                   max_width: int = 384, window: int = 2, focal_px: float | None = None,
                   fps_override: float | None = None) -> Path:
    if not modes or len(set(modes)) != len(modes) or any(mode not in MODES for mode in modes):
        raise ValueError("比較方式が不正・重複しています")
    if min(stride, limit, max_width, window) < 1:
        raise ValueError("フレーム間隔・件数・幅・ウィンドウは正の整数にしてください")
    if focal_px is not None and (not math.isfinite(focal_px) or focal_px <= 0):
        raise ValueError("焦点距離は正の有限数にしてください")
    if fps_override is not None and (not math.isfinite(fps_override) or fps_override <= 0):
        raise ValueError("FPSは正の有限数にしてください")
    video = video.resolve(strict=True)
    timing_path = video.with_suffix(".timing.json")
    frame_times = None
    if timing_path.exists() and fps_override is None:
        timing = json.loads(timing_path.read_text(encoding="utf-8"))
        fps_override = timing["fps"]
        frame_times = timing["frame_times_s"]
        if (not frame_times or not math.isfinite(fps_override) or fps_override <= 0
                or any(not math.isfinite(t) for t in frame_times)
                or any(b <= a for a, b in zip(frame_times, frame_times[1:]))):
            raise ValueError("録画の時刻ファイルが不正です")
    output.mkdir(parents=True, exist_ok=False)
    source_frames = output / "source_frames"
    source_frames.mkdir()
    logging.info("結果保存先: %s", output)
    rows: list[dict] = []
    writer = None
    with ExitStack() as stack:
        estimators: dict[str, PoseModel] = {}
        if "mediapipe" in modes or "depth" in modes:
            logging.info("MediaPipeを読み込み")
            estimators["mediapipe"] = MediaPipePose()
            stack.callback(estimators["mediapipe"].close)
        if "rtmpose" in modes:
            logging.info("RTMPoseを読み込み（初回は公式配布モデルをダウンロード）")
            estimators["rtmpose"] = RTMPose()
            stack.callback(estimators["rtmpose"].close)
        depth_model = None
        if "depth" in modes:
            logging.info("Depth Pro 2 SをCPUで読み込み（初回はS約97MB＋焦点推定約94MBをダウンロード）")
            depth_model = DepthPose(window, focal_px)
            stack.callback(depth_model.close)
        raw = stack.enter_context((output / "frames.jsonl").open("w", encoding="utf-8"))
        previous_timestamp = -1
        frame_count, source_fps, diagonal = 0, 0.0, 1.0
        start = time.perf_counter()
        for index, timestamp, frame, source_fps in read_frames(video, stride, limit, max_width, fps_override):
            if frame_times is not None:
                if index >= len(frame_times):
                    raise ValueError("動画と録画時刻のフレーム数が一致しません")
                timestamp = frame_times[index]
            stamp = max(previous_timestamp + 1, round(timestamp * 1000))
            previous_timestamp = stamp
            estimates: dict[str, Estimate] = {}
            durations: dict[str, float] = {}
            for mode, estimator in estimators.items():
                tick = time.perf_counter()
                estimates[mode] = estimator.infer(frame, stamp)
                durations[mode] = time.perf_counter() - tick
            if depth_model is not None:
                tick = time.perf_counter()
                estimates["depth"] = depth_model.infer(frame, estimates["mediapipe"])
                durations["depth"] = time.perf_counter() - tick + durations["mediapipe"]
                depth_map = estimates["depth"].depth_map
                np.savez_compressed(output / f"depth_{index:06d}.npz", depth=depth_map,
                                    focal_px=estimates["depth"].focal_px, video_time_s=timestamp)
            panels = []
            titles = {"mediapipe": "MediaPipe：関節中心の推定",
                      "rtmpose": "RTMPose：2Dのみ・Zなし", "depth": "Depth Pro 2：表面深度 0〜6m"}
            for mode in modes:
                estimate = estimates[mode]
                if estimate.people > 1:
                    logging.warning("frame %d %s: 複数人検出。1人だけ映してください", index, mode)
                row = estimate_row(mode, index, timestamp, durations[mode], estimate)
                rows.append(row)
                raw.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                panels.append(draw_overlay(frame, estimate, titles[mode], durations[mode], mode == "depth"))
            raw.flush()
            mosaic = np.concatenate(panels, axis=1)
            if writer is None:
                height, width = mosaic.shape[:2]
                writer = cv2.VideoWriter(str(output / "comparison.avi"), cv2.VideoWriter_fourcc(*"MJPG"),
                                         source_fps / stride, (width, height))
                stack.callback(writer.release)
                if not writer.isOpened():
                    raise RuntimeError("比較動画を書き出せません")
                save_jpeg(output / "preview.jpg", mosaic)
            writer.write(mosaic)
            save_jpeg(source_frames / f"{index:06d}.jpg", frame)
            diagonal = math.hypot(*frame.shape[:2])
            frame_count += 1
            logging.info("%d/%d件 frame=%d t=%.2fs %s", frame_count, limit, index, timestamp,
                         " / ".join(f"{mode}={durations[mode]:.2f}s" for mode in modes))
        wall = time.perf_counter() - start
    if frame_count == 0:
        raise ValueError("比較できるフレームがありません")
    with video.open("rb") as source:
        sha = hashlib.file_digest(source, "sha256").hexdigest()
    import importlib.metadata
    versions = {name: importlib.metadata.version(name) for name in ("mediapipe", "rtmlib", "numpy", "opencv-python")}
    if depth_model is not None:
        versions.update({name: importlib.metadata.version(name) for name in ("depth_pro_2", "torch", "timm")})
    metadata = {
        "video": str(video), "video_sha256": sha, "modes": modes, "frames": frame_count,
        "source_fps": source_fps, "stride": stride, "max_width": max_width, "depth_window": window,
        "supplied_focal_px_at_resized_width": focal_px, "device": "cpu",
        "wall_seconds_without_model_loading": wall, "versions": versions,
        "notes": [
            "Depth Pro 2 uses only the same sampled frames in an unbuffered stream; not every original video frame.",
            "Depth coordinates are visible surface estimates, not joint centers. RTMPose has no Z.",
            "All models use the same resized frame. Resizing can affect inferred metric scale.",
            "MediaPipe points use normalized landmarks mapped to resized image; world coordinates are not V2 body-frame coordinates.",
            "No ground truth: these metrics do not measure absolute 3D accuracy.",
            "Depth pose detection is reused MediaPipe; it does not improve the 2D landmark detector.",
        ],
    }
    write_points_csv(output, rows)
    write_z_chart(output, rows)
    write_3d_view(output, rows, modes)
    write_report(output, metrics(rows, diagonal), metadata)
    logging.info("比較完了: %s", output / "report.html")
    return output / "report.html"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("record", help="1台のカメラで比較用動画を録画")
    record.add_argument("--camera", type=int, default=0)
    record.add_argument("--seconds", type=float, default=5)
    record.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run", help="同じ録画で方式を比較")
    run.add_argument("video", type=Path)
    run.add_argument("--models", nargs="+", choices=MODES, default=list(MODES))
    run.add_argument("--output", type=Path, default=ROOT / "results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.add_argument("--stride", type=int, default=5)
    run.add_argument("--limit", type=int, default=30)
    run.add_argument("--max-width", type=int, default=384)
    run.add_argument("--depth-window", type=int, default=2)
    run.add_argument("--focal-px", type=float, help="処理後の画像幅に対応した既知の焦点距離px。省略時はAI推定")
    run.add_argument("--fps", type=float, help="外部動画のFPSを明示する場合だけ指定")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.command == "record":
        if args.camera < 0 or not math.isfinite(args.seconds) or args.seconds <= 0:
            parser.error("カメラは0以上、秒数は正の有限数にしてください")
        record_video(args.output, args.camera, args.seconds)
    else:
        run_comparison(args.video, args.output, args.models, args.stride, args.limit, args.max_width,
                       args.depth_window, args.focal_px, args.fps)


if __name__ == "__main__":
    main()
