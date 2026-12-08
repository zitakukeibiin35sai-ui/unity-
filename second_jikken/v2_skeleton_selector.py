"""V2選択PC：Tポーズ校正、骨の選択、固定長の3D骨格をUnityへ送信。"""
# 【変更は起動コマンドで】3台：python v2_skeleton_selector.py --cameras A B C
# カメラから5008で受信し、Unityへ5007で送る。V1とポートを分離している。
# Unityが別PCなら --unity-host でIPを指定する。
import argparse
import logging
import select
import socket
import time
import tkinter as tk
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from tkinter import messagebox, ttk

import cv2

from v1_angle_processing import encode_packet, port_number, positive_number
from v2_skeleton_processing import (
    CALIBRATION_SECONDS, SkeletonSelector, TposeCalibration, draw_panel,
    load_calibration, save_calibration, skeleton_packet,
)
from legacy_pose_hand_sender import japanese_font


class CalibrationProfiles:
    def __init__(self, folder: Path, initial_path: Path, duration: float) -> None:
        self.folder = folder
        self.path = initial_path
        self.name = initial_path.stem
        self.calibration = TposeCalibration(duration)
        self.lengths = load_calibration(initial_path) if initial_path.exists() else None
        self.status = "校正データを読込済み" if self.lengths is not None else "未校正：本人のTポーズで校正してください"

    def path_for(self, name: str) -> Path:
        reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                    *(f"LPT{i}" for i in range(1, 10))}
        if (not 1 <= len(name) <= 32 or name != name.strip() or name.endswith(".")
                or any(c in '\\/:*?"<>|' or ord(c) < 32 for c in name)
                or name.split(".")[0].upper() in reserved):
            raise ValueError("名前は1〜32文字。前後の空白・末尾の点・パス記号・Windows予約名は使えません")
        return self.folder / f"{name}.json"

    def names(self) -> list[str]:
        if not self.folder.exists():
            return []
        return sorted(path.stem for path in self.folder.iterdir()
                      if path.is_file() and path.suffix.lower() == ".json")

    def activate(self, name: str) -> None:
        path = self.path_for(name)
        lengths = load_calibration(path) if path.exists() else None
        # 読込に成功してから切り替える。別人の収集途中データや旧校正は引き継がない。
        self.path, self.name, self.lengths = path, name, lengths
        self.calibration = TposeCalibration(self.calibration.duration)
        self.status = "人別データを読込済み" if lengths is not None else "新しい人へ切替：本人のTポーズで校正してください"

    def save_as(self, name: str, *, overwrite: bool = False) -> None:
        if self.calibration.started_at is not None:
            raise ValueError("校正収集中は別名保存できません。校正の終了を待ってください")
        if self.lengths is None:
            raise ValueError("保存できる校正がありません。先に本人のTポーズで校正してください")
        path = self.path_for(name)
        if path.exists() and not overwrite:
            raise ValueError("同じ名前のデータがあります。上書きを確認してください")
        path.parent.mkdir(parents=True, exist_ok=True)
        save_calibration(path, self.lengths)
        self.path, self.name = path, name
        self.calibration = TposeCalibration(self.calibration.duration)
        self.status = "使用中の校正を別名保存しました（コピーした骨長を使用）"

    def start(self, now: float) -> None:
        self.calibration.start(now)
        self.status = f"校正開始：本人のTポーズで{self.calibration.duration:g}秒静止"

    def finish(self, now: float) -> None:
        try:
            lengths = self.calibration.finish(now)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            save_calibration(self.path, lengths)
        except (ValueError, OSError) as error:
            retained = "以前の校正は維持" if self.lengths is not None else "未校正のまま"
            self.status = f"校正失敗（{retained}）：{error}"
            raise
        else:
            self.lengths = lengths
            self.status = "校正を保存・更新しました。腕や脚を動かしてください"
        finally:
            self.calibration.started_at = None


class CalibrationManager:
    def __init__(self, profiles: CalibrationProfiles, root: tk.Tk) -> None:
        self.profiles, self.root = profiles, root
        root.title("V2 人別の校正データ管理")
        root.protocol("WM_DELETE_WINDOW", root.withdraw)
        frame = ttk.Frame(root, padding=12)
        frame.grid(sticky="nsew")
        self.current_var = tk.StringVar(root)
        self.path_var = tk.StringVar(root)
        self.status_var = tk.StringVar(root)
        self.name_var = tk.StringVar(root)
        ttk.Label(frame, textvariable=self.current_var, wraplength=560).grid(row=0, column=0, columnspan=3, sticky="w")
        ttk.Label(frame, textvariable=self.path_var, wraplength=560).grid(row=1, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Label(frame, text="名前を入力、または保存済みの人を選択：").grid(row=2, column=0, columnspan=3, sticky="w")
        self.names_box = ttk.Combobox(frame, textvariable=self.name_var, width=38)
        self.names_box.grid(row=3, column=0, columnspan=3, sticky="ew", pady=6)
        self.activate_button = ttk.Button(frame, text="新規作成／読み込み", command=self.activate)
        self.activate_button.grid(row=4, column=0, padx=3)
        self.save_button = ttk.Button(frame, text="使用中の校正を別名保存", command=self.save_as)
        self.save_button.grid(row=4, column=1, padx=3)
        self.calibrate_button = ttk.Button(frame, text="使用中の人を再校正・更新", command=self.calibrate)
        self.calibrate_button.grid(row=4, column=2, padx=3)
        ttk.Label(frame, textvariable=self.status_var, wraplength=560).grid(row=5, column=0, columnspan=3, sticky="w", pady=10)
        ttk.Label(frame, wraplength=560, text=(
            "別の人は「新規作成／読み込み」で切り替えてから本人を校正してください。\n"
            "別名保存は骨長のコピーです。別人の体格に合う校正にはなりません。\n"
            "校正ボタンは入力欄ではなく、上の「使用中」の人を更新します。\n"
            "閉じても計測は続きます。選択画面のPキーで再表示できます。"
        )).grid(row=6, column=0, columnspan=3, sticky="w")
        self.refresh()

    def sync_status(self) -> None:
        state = "校正あり" if self.profiles.lengths is not None else "未校正"
        self.current_var.set(f"使用中：{self.profiles.name}（{state}）")
        self.path_var.set(f"保存先：{self.profiles.path}")
        self.status_var.set(self.profiles.status)

    def refresh(self) -> None:
        self.names_box["values"] = self.profiles.names()
        self.sync_status()

    def run(self, action: Callable[[], None]) -> None:
        try:
            action()
            self.refresh()
        except (ValueError, OSError) as error:
            self.profiles.status = f"操作失敗：{error}"
            self.status_var.set(self.profiles.status)
            logging.error(self.profiles.status)
            messagebox.showerror("校正データの操作に失敗", str(error), parent=self.root)
        else:
            logging.info("[%s] %s", self.profiles.name, self.profiles.status)

    def activate(self) -> None:
        self.run(lambda: self.profiles.activate(self.name_var.get()))

    def save_as(self) -> None:
        def save() -> None:
            name = self.name_var.get()
            path = self.profiles.path_for(name)
            overwrite = path.exists()
            if overwrite and not messagebox.askyesno(
                "上書き確認", f"「{name}」の保存済みデータを上書きしますか？", parent=self.root,
            ):
                self.profiles.status = "別名保存をキャンセルしました"
                return
            self.profiles.save_as(name, overwrite=overwrite)
        self.run(save)

    def calibrate(self) -> None:
        self.run(lambda: self.profiles.start(time.monotonic()))

    def pump(self) -> None:
        self.sync_status()
        self.root.update()

    def show(self) -> None:
        self.root.deiconify()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", nargs="+", default=["A", "B", "C"])
    parser.add_argument("--listen-port", type=port_number, default=5008)
    parser.add_argument("--unity-host", default="127.0.0.1")
    parser.add_argument("--unity-port", type=port_number, default=5007)
    parser.add_argument("--timeout", type=positive_number, default=0.75)
    parser.add_argument("--rate", type=positive_number, default=30)
    # 【本人ごとに保存】別の人を撮る場合は別名を指定、またはCキーで再校正する。
    parser.add_argument("--calibration", type=Path,
                        default=Path(__file__).with_name("calibration_v2.json"))
    parser.add_argument("--profiles-dir", type=Path, default=Path(__file__).with_name("calibrations_v2"),
                        help="人別の校正データを保存するフォルダー")
    parser.add_argument("--calibrate", action="store_true", help="起動直後に校正を開始")
    # 【低FPSのとき】--calibration-seconds 10 で収集時間を延ばす。必要件数・指標は変えない。
    parser.add_argument("--calibration-seconds", type=positive_number, default=CALIBRATION_SECONDS,
                        help="校正の収集時間（3秒以上、既定3秒）")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args(argv)
    if len(set(args.cameras)) != len(args.cameras) or any(
        not 1 <= len(name) <= 16 or not name.isascii() or not all(c.isalnum() or c in "_-" for c in name)
        for name in args.cameras
    ):
        parser.error("カメラ名は重複なしの半角英数字・下線・ハイフン1〜16文字")
    if args.listen_port == args.unity_port or args.rate > 120:
        parser.error("受信とUnity送信ポートは別、送信頻度は120Hz以下にしてください")
    if args.calibration_seconds < CALIBRATION_SECONDS:
        parser.error("--calibration-seconds は3秒以上にしてください")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    selector = SkeletonSelector(args.cameras, args.timeout)
    profiles = CalibrationProfiles(args.profiles_dir, args.calibration, args.calibration_seconds)
    logging.info("[%s] %s", profiles.name, profiles.status)
    if not args.no_window:
        japanese_font()
    session, seq = uuid.uuid4().hex, 0
    with ExitStack() as stack:
        receiver = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        transmitter = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
        receiver.bind(("0.0.0.0", args.listen_port))
        receiver.setblocking(False)
        stack.callback(cv2.destroyAllWindows)
        manager = None
        if not args.no_window:
            root = tk.Tk()
            stack.callback(root.destroy)
            manager = CalibrationManager(profiles, root)
        now = time.monotonic()
        next_tick = next_log = now
        if args.calibrate:
            profiles.start(now)
        logging.info("V2受信%d → Unity %s:%d。校正保存先: %s",
                     args.listen_port, args.unity_host, args.unity_port, args.calibration)
        try:
            while True:
                ready, _, _ = select.select([receiver], [], [], max(0.0, next_tick - time.monotonic()))
                if ready:
                    for _ in range(128):
                        try:
                            data, address = receiver.recvfrom(65535)
                        except BlockingIOError:
                            break
                        try:
                            accepted = selector.ingest(data, time.monotonic(), profiles.calibration)
                        except ValueError as error:
                            logging.warning("%sのパケットを除外: %s", address, error)
                        else:
                            if not accepted:
                                logging.debug("旧・重複パケットを除外: %s", address)
                            else:
                                reply = profiles.calibration.probe_reply(accepted)
                                if reply is not None:
                                    try:
                                        receiver.sendto(encode_packet(reply), address)
                                    except OSError as error:
                                        logging.warning("%sへの校正診断通知に失敗: %s", address, error)
                now = time.monotonic()
                if now < next_tick:
                    continue
                if manager is not None:
                    manager.pump()
                    now = time.monotonic()
                calibration = profiles.calibration
                if calibration.started_at is not None:
                    elapsed = now - calibration.started_at
                    profiles.status = f"校正中 {min(elapsed, calibration.duration):.1f}/{calibration.duration:g}秒：Tポーズで静止"
                    if elapsed >= calibration.duration:
                        missing = [name for name, state in selector.states.items()
                                   if state.probe is not None and name not in calibration.compared_cameras]
                        if missing:
                            logging.warning("校正中のRTMPose比較データなし: %s", ", ".join(missing))
                        try:
                            profiles.finish(now)
                        except (ValueError, OSError):
                            logging.error("[%s] %s", profiles.name, profiles.status)
                        else:
                            logging.info("[%s] %s", profiles.name, profiles.status)
                bones = selector.select(now)
                # 校正中は旧骨格を表示しない。失敗後は以前の校正を維持し、失敗理由を通知する。
                active_lengths = profiles.lengths if calibration.started_at is None else None
                status = f"[{profiles.name}] {profiles.status}"
                packet = skeleton_packet(bones, active_lengths, session, seq, status)
                transmitter.sendto(encode_packet(packet), (args.unity_host, args.unity_port))
                seq += 1
                if now >= next_log:
                    logging.info("%s、有効骨%d/13", status, sum(b["valid"] for b in packet["bones"]))
                    if calibration.samples:
                        details = [
                            f"{name}: {len(samples)}/10件、指標{calibration.diagnostics[name][1]:.2f}、"
                            f"{calibration.diagnostics[name][2] or '収集可'}"
                            for name, samples in calibration.samples.items()
                        ]
                        logging.info("校正収集状況: %s", " / ".join(details))
                        for camera, issues in calibration.pose_issues.items():
                            for issue in issues:
                                logging.info("校正期間の直近Tポーズ診断 %s: %s", camera, issue)
                    next_log = now + 2
                if not args.no_window:
                    cv2.imshow("V2 fixed skeleton", draw_panel(packet, status, calibration))
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:
                        break
                    if key in (ord("c"), ord("C")):
                        profiles.start(time.monotonic())
                        logging.info("[%s] %s", profiles.name, profiles.status)
                    if key in (ord("p"), ord("P")) and manager is not None:
                        manager.show()
                next_tick = now + 1.0 / args.rate
        except KeyboardInterrupt:
            logging.info("V2選択・送信を終了します")


if __name__ == "__main__":
    main()
