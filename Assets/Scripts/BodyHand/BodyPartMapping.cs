using System;
using System.Collections.Generic;
using UnityEngine;

namespace BodyHandControl
{
    /// <summary>
    /// 認識可能な身体の部位
    /// </summary>
    public enum BodyPart
    {
        HeadPitch,         // 頭の上下
        HeadYaw,           // 頭の左右
        LeftArm,           // 左腕
        RightArm,          // 右腕
        LeftLeg,           // 左足
        RightLeg,          // 右足（例: 右足を上げると中指が動くなど）
        LeftFoot,          // 左足首/つま先
        RightFoot,         // 右足首/つま先
        TorsoLean,         // 上体の傾き
        CustomSensor1,     // 将来の外部センサー用
        CustomSensor2
    }

    /// <summary>
    /// ゲーム内の手の制御対象部位
    /// </summary>
    public enum HandTargetPart
    {
        Thumb,             // 親指
        IndexFinger,       // 人差し指
        MiddleFinger,      // 中指
        RingFinger,        // 薬指
        PinkyFinger,       // 小指
        WristPositionX,    // 手首の位置 X
        WristPositionY,    // 手首の位置 Y
        WristPositionZ,    // 手首の位置 Z
        WristRotationX,    // 手首の回転 X
        WristRotationY,    // 手首の回転 Y
        WristRotationZ     // 手首の回転 Z
    }

    /// <summary>
    /// 身体の部位から手の部位への個別マッピング設定
    /// </summary>
    [Serializable]
    public class BodyToHandMapEntry
    {
        public string label;
        public BodyPart sourceBodyPart;
        public HandTargetPart targetHandPart;
        [Range(0.1f, 5f)] public float sensitivity = 1.0f;
        public bool invert = false;
    }
}
