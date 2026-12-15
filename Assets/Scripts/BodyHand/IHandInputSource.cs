using System;
using UnityEngine;

namespace BodyHandControl
{
    /// <summary>
    /// 手のポーズ（手首および各指の曲げ・姿勢）データ
    /// </summary>
    [Serializable]
    public class HandPoseData
    {
        [Header("Wrist (手首の位置・回転オフセット)")]
        public Vector3 wristPositionOffset = Vector3.zero;
        public Vector3 wristRotationOffset = Vector3.zero;

        [Header("Fingers Bend Value (0.0: 開く 〜 1.0: 握る)")]
        [Range(0f, 1f)] public float thumbBend = 0f;
        [Range(0f, 1f)] public float indexBend = 0f;
        [Range(0f, 1f)] public float middleBend = 0f;
        [Range(0f, 1f)] public float ringBend = 0f;
        [Range(0f, 1f)] public float pinkyBend = 0f;

        [Header("Fingers Spread Value (-1.0: 閉じる 〜 1.0: 開く)")]
        [Range(-1f, 1f)] public float spread = 0f;
    }

    /// <summary>
    /// 手の入力ソース共通インターフェース
    /// カメラ、センサー、キーボードデバッグ、身体部位マッピングなど、
    /// すべての入力はこのインターフェースを通じてHandControllerに渡されます。
    /// </summary>
    public interface IHandInputSource
    {
        /// <summary>
        /// 現在のフレームの手ポーズデータを取得
        /// </summary>
        HandPoseData GetHandPose();
    }
}
