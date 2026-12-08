# 班員向け：骨格推定とUnityのセットアップ（Windows）

この配布には **通常V2**、**RTMPoseのTポーズ診断**、**RTMPoseの複数カメラ3D（RT3D）** が入っています。録画比較アプリとDepth Pro 2は入っていません。

## 1. ダウンロードするもの

| ダウンロード | 誰に必要？ | 使い方・置き場所 |
|---|---|---|
| **このプロジェクト** | 全員 | GitHubの **Code → Download ZIP** から取得し、右クリック → **すべて展開**。このREADMEが入った `second_jikken` フォルダーを開く |
| **[uvの公式インストール手順](https://docs.astral.sh/uv/getting-started/installation/)** | Pythonを動かすPC | 下のWindows用コマンドでインストール。Python 3.12と必要なライブラリはセットアップで取得するため、別途Pythonを探す必要はない |
| **[MediaPipe Heavyモデル（直接ダウンロード）](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task)** | **通常V2のカメラPC**（RTMPoseのTポーズ診断を付ける場合も必要） | `pose_landmarker_heavy.task` をこのREADMEと同じ階層に置く。`pose_compare` の中ではない。選択だけを行うPCやRT3DのみのPCには不要 |
| **[Unity Hub（公式）](https://unity.com/download)** | Unityを表示するPCで未導入の場合のみ | 班のプロジェクトと同じバージョンのUnity Editorを入れる |

**RTMPoseのモデルは手動ダウンロード不要です。** RTMPoseを使うカメラPCで初回起動時に自動取得されます。初回はインターネットに接続してください。校正用のChArUcoボードも購入・ダウンロード不要で、下のコマンドで印刷用PNGを生成します。

## 2. Python環境を作る（各PCで最初の1回）

1. PowerShellを開きます。`uv` が入っていなければ次を実行し、インストール後にPowerShellを開き直します。

   ```powershell
   winget install --id astral-sh.uv -e
   uv --version
   ```

   `winget` が使えない場合は、上の公式インストール手順の **Windows** を参照してください。

2. エクスプローラーでこのREADMEのあるフォルダーを開き、アドレスバーに `powershell` と入力して Enter。そこで次を実行します。

   ```powershell
   .\pose_compare\setup_pose_comparison.ps1 -WithoutDepth
   ```

   スクリプト実行がブロックされる場合は、ポリシーを変えず、代わりに次の2行を実行できます。1行目が成功してから2行目を実行してください。

   ```powershell
   uv venv --python 3.12 .\pose_compare\.venv
   uv pip install --python '.\pose_compare\.venv\Scripts\python.exe' -r '.\pose_compare\requirements.txt'
   ```

   `pose_compare` は環境と共通処理の置き場所です。**録画比較アプリを起動する必要はありません。**

## 3. まず通常V2を1台で動かす

このREADMEのあるフォルダーでPowerShellを2つ開き、別々に実行します。

```powershell
# 1つ目：選択側
& '.\pose_compare\.venv\Scripts\python.exe' .\v2_skeleton_selector.py --cameras A
```

```powershell
# 2つ目：カメラ側
& '.\pose_compare\.venv\Scripts\python.exe' .\v2_skeleton_camera_sender.py --cam A --host 127.0.0.1
```

正面で全身を映し、選択側の **V2 fixed skeleton** ウィンドウをクリックして **C** を押し、Tポーズで静止します。カメラPCが別なら、`127.0.0.1` を**選択PCのIPv4アドレス**に置き換えます。

**Tポーズが通りにくいとき**は、カメラ側を止めて、同じカメラコマンドの末尾に `--rtmpose-calibration-check` を付けて再起動します。選択側で C を押し、ターミナルの `校正比較` に出る **MediaPipe XY／RTMPose XY／MediaPipe 3D** を見ます。診断だけなので校正の合否は変わりません。

## 4. RT3Dを試す（カメラ2台以上）

通常V2とは別の試験モードです。**Heavy・Depth Pro 2は不要**です。通常V2のカメラ送信を停止してから試します。

1. **ボードを作って印刷**します。

   ```powershell
   & '.\pose_compare\.venv\Scripts\python.exe' .\rtmpose_multiview_3d.py board --output board.png
   ```

2. カメラを固定します。最初は **正面と斜め前** に置き、両方からボードの表が見えるようにします。各カメラで、ボードを持ち替えながら撮る `intrinsic` 用と、同じ場所に固定したまま撮る `common.png` を用意します。印刷した**1マスの辺**を測ります。
3. [RT3Dの詳しい手順](README_V2.md#rtmposeで複数カメラから3dを測る試験モード) に沿って `rig.json` を作り、**選択側 → 集約側 → 各カメラ**の順で起動します。選択側もこの案内で作った `.\pose_compare\.venv\Scripts\python.exe` を使えます。別PCなら時計を合わせ、カメラの送信先を集約PCのIPv4にします。
4. ボードは片付け、**カメラを動かさず**に選択側で C を押して、本人のTポーズを校正します。カメラを動かしたり解像度や画角を変えたりしたら、ボードでの校正をやり直します。

## 5. Unityに表示する

[SkeletonUdpReceiverV2.cs](SkeletonUdpReceiverV2.cs) をUnityプロジェクトの `Assets` にコピーし、空のGameObjectに **SkeletonUdpReceiverV2** を追加します。**Listen Portは5007**。UnityをPlayし、Python側のTポーズ校正が成功すると骨格が表示されます。Unityが別PCなら、選択側の起動時に `--unity-host UnityのPCのIPv4` を追加します。[Unityの画面設定・トラブル対処](README_V2.md#6-unityで点と骨格線を表示する)。

## 班に共有するファイル

この配布フォルダーの初期ファイルだけを共有します。セットアップ後に増える `.venv`、モデル、録画、ボード撮影画像、`rig.json`、人別校正データはアップロードしません。アップロード前に [.gitignore](.gitignore) も含まれていることを確認してください。
