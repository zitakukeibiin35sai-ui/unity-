"""V2カメラPC：体基準の骨方向・長さ・見えやすさを送信する。"""
# 【各班員の設定】--cam はA/B/Cと別々、--host は全員「選択PCのIP」。
# 例：python v2_skeleton_camera_sender.py --cam A --host 192.168.1.50
# V2受信ポートは5008。旧版のTARGET_IPやCAM_NAMEは使わない。
import argparse
import json
import logging
import math
import socket
import time
import uuid
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from v1_angle_processing import dot, encode_packet, port_number, subtract, unit
from v2_skeleton_processing import (
    PROBE_LEASE_MS, PROBE_PROTOCOL, TposeChecks, Vector, camera_observations, camera_packet,
    t_pose_display_lines, t_pose_issues, valid_token,
)
from pose_compare.run_pose_comparison import Estimate, NAMES, RTMPose
from legacy_pose_hand_sender import CONNECTIONS, MODEL_PATH, japanese_font
from PIL import Image, ImageDraw
import numpy as np


def rtmpose_xy_issues(estimate: Estimate) -> list[str]:
    if estimate.people != 1:
        return [f"判定不可：人物検出 {estimate.people}人（1人必要）"]
    points: dict[str, Vector] = {}
    missing = []
    for name, point in zip(NAMES, estimate.xy):
        if point is None:
            side, part = name.split("_", 1)
            label = {"shoulder": "肩", "elbow": "肘", "wrist": "手首",
                     "hip": "腰", "knee": "膝", "ankle": "足首"}[part]
            missing.append(("左" if side == "left" else "右") + label)
        else:
            points[name] = (*point, 0.0)
    if missing:
        return ["判定不可：未検出・低指標 " + "、".join(missing)]
    try:
        ls, rs, lh, rh = (points[name] for name in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
        right = unit(subtract(rs, ls))
        up = (-right[1], right[0], 0.0)
        torso = (ls[0] + rs[0] - lh[0] - rh[0], ls[1] + rs[1] - lh[1] - rh[1], 0.0)
        orientation = dot(torso, up)
        if abs(orientation) < 1e-6:
            return ["判定不可：画像上の体軸を作れません"]
        if orientation < 0:
            up = (-up[0], -up[1], 0.0)
    except ValueError:
        return ["判定不可：画像上の肩の位置が重なっています"]
    return t_pose_issues({name: (dot(p, right), dot(p, up), 0.0) for name, p in points.items()}, xy_only=True)


class CalibrationProbe:
    def __init__(self, target: tuple[str, int], session: str) -> None:
        self.target = target
        self.session = session
        self.seq = -1
        self.token: str | None = None
        self.expires = 0.0
        self.sent: deque[tuple[int, float]] = deque(maxlen=128)

    def poll(self, sock: socket.socket) -> str | None:
        sent = dict(self.sent)
        for _ in range(128):
            try:
                data, address = sock.recvfrom(2048)
            except BlockingIOError:
                break
            except ConnectionResetError:
                logging.warning("校正診断通知を受信できません。選択PCの受信ポートを確認してください")
                break
            if address != self.target:
                continue
            try:
                reply = json.loads(data)
            except (UnicodeDecodeError, json.JSONDecodeError):
                logging.warning("不正な校正診断通知を無視しました")
                continue
            if not isinstance(reply, dict):
                continue
            seq, lease, token = reply.get("seq"), reply.get("lease_ms"), reply.get("token")
            if (reply.get("protocol") != PROBE_PROTOCOL or reply.get("session_id") != self.session
                    or type(seq) is not int or seq <= self.seq or seq not in sent
                    or type(lease) is not int or not 0 <= lease <= PROBE_LEASE_MS
                    or (not valid_token(token) if lease else token is not None)):
                continue
            self.seq, self.token = seq, token
            self.expires = sent[seq] + lease / 1000
        return self.token if time.monotonic() < self.expires else None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cam", required=True, help="自分のカメラ名（A/B/Cなど）")
    parser.add_argument("--host", required=True, help="選択PCのIPv4アドレス")
    # 【全員でそろえる】v2_skeleton_selector.pyの --listen-port と同じ値。
    parser.add_argument("--port", type=port_number, default=5008)
    parser.add_argument("--camera", type=int, default=0, help="このPCのカメラ番号")
    parser.add_argument("--model", type=Path, help="MediaPipeの .task ファイル（既定はHeavy）")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--rtmpose-calibration-check", action="store_true",
                        help="校正中だけRTMPoseの2D判定を比較（採否は変更しない）")
    args = parser.parse_args(argv)
    if (not 1 <= len(args.cam) <= 16 or not args.cam.isascii()
            or not all(c.isalnum() or c in "_-" for c in args.cam) or args.camera < 0):
        parser.error("カメラ名は半角英数字・下線・ハイフン1〜16文字、番号は0以上")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    font = japanese_font() if not args.no_window else None
    folder = Path(__file__).resolve().parent
    model_path = args.model if args.model is not None else folder / MODEL_PATH
    model_buffer = model_path.read_bytes()
    logging.info("MediaPipeモデル: %s", model_path)
    session = uuid.uuid4().hex
    with ExitStack() as stack:
        sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        probe = None
        rtmpose = None
        target = (args.host, args.port)
        if args.rtmpose_calibration_check:
            target = (socket.gethostbyname(args.host), args.port)
            sock.bind(("0.0.0.0", 0))
            sock.setblocking(False)
            probe = CalibrationProbe(target, session)
            logging.info("校正診断用RTMPoseを読み込み（推論は校正中のみ）")
            rtmpose = RTMPose()
            stack.callback(rtmpose.close)
        model = stack.enter_context(vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_buffer=model_buffer),
                running_mode=vision.RunningMode.VIDEO, num_poses=1,
            )
        ))
        cap = cv2.VideoCapture(args.camera)
        stack.callback(cv2.destroyAllWindows)
        stack.callback(cap.release)
        if not cap.isOpened():
            raise RuntimeError(f"カメラ {args.camera} を開けません")
        start = time.monotonic()
        timestamp = -1
        seq = 0
        fps = 0.0
        fps_started = start
        fps_seq = 0
        logging.info("V2 %s → %s:%d（終了 Ctrl+C / Esc）", args.cam, args.host, args.port)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("カメラから画像を取得できません")
                token = probe.poll(sock) if probe is not None else None
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                timestamp = max(timestamp + 1, int((time.monotonic() - start) * 1000))
                result = model.detect_for_video(image, timestamp)
                height, width = frame.shape[:2]
                checks = TposeChecks() if token is not None else None
                bones, t_pose, pose_issues = camera_observations(result, width, height, checks)
                comparison = {} if probe is not None else None
                if token is not None and checks is not None and rtmpose is not None:
                    rt_issues = rtmpose_xy_issues(rtmpose.infer(frame, timestamp))
                    comparison = {"token": token, "lines": checks.comparison_lines(rt_issues)}
                sock.sendto(encode_packet(camera_packet(args.cam, session, seq, bones, t_pose, pose_issues, comparison)),
                            target)
                if probe is not None:
                    probe.sent.append((seq, time.monotonic()))
                seq += 1
                now = time.monotonic()
                if now - fps_started >= 2.0:
                    fps = (seq - fps_seq) / (now - fps_started)
                    fps_seq, fps_started = seq, now
                    logging.info("%s: 推定・送信 %.1f FPS、有効骨%d/13、Tポーズ=%s",
                                 args.cam, fps, sum(b.valid for b in bones), t_pose)
                    for issue in pose_issues:
                        logging.info("%s: Tポーズ不合格：%s", args.cam, issue)
                if args.no_window:
                    continue
                assert font is not None
                if result.pose_landmarks:
                    points = result.pose_landmarks[0]
                    for a, b in CONNECTIONS:
                        if all(math.isfinite(v) for i in (a, b) for v in (points[i].x, points[i].y)):
                            cv2.line(frame, (int(points[a].x * width), int(points[a].y * height)),
                                     (int(points[b].x * width), int(points[b].y * height)), (0, 220, 0), 2)
                cv2.imshow(f"V2 Camera {args.cam}", cv2.flip(frame, 1))
                pose_lines = t_pose_display_lines({args.cam: pose_issues}, font, 920)
                panel = Image.new("RGB", (950, 170 + 28 * len(pose_lines)), (25, 25, 25))
                draw = ImageDraw.Draw(panel)
                draw.text((15, 15), f"カメラ {args.cam}　有効な骨 {sum(b.valid for b in bones)}/13",
                          font=font, fill="white")
                draw.text((15, 50), "Tポーズとして認識中" if t_pose else "校正時は腕を横に伸ばし、脚を伸ばして静止",
                          font=font, fill=(255, 210, 80))
                draw.text((15, 85), f"送信先 {args.host}:{args.port}　送信 {seq}件　推定・送信 {fps:.1f} FPS",
                          font=font, fill="white")
                draw.text((15, 120), "校正の開始は選択PCの確認画面でCキー。ここでは骨の方向を送信します。",
                          font=font, fill="white")
                for index, line in enumerate(pose_lines):
                    draw.text((15, 170 + index * 28), line, font=font, fill=(255, 210, 80))
                cv2.imshow("V2 camera status", cv2.cvtColor(np.asarray(panel), cv2.COLOR_RGB2BGR))
                if cv2.waitKey(1) & 0xFF == 27:
                    break
        except KeyboardInterrupt:
            logging.info("V2カメラ送信を終了します")


if __name__ == "__main__":
    main()
