using UnityEngine;
using System.Collections.Generic;

namespace BodyHandControl
{
    /// <summary>
    /// 入力ソースからのデータに基づき、手のボーンを回転させてポーズを適用するクラス
    /// </summary>
    public class HandController : MonoBehaviour
    {
        [Header("Input Source")]
        [Tooltip("IHandInputSourceを実装したコンポーネントを指定します")]
        public MonoBehaviour inputSourceComponent;
        private IHandInputSource _inputSource;

        [Header("Bone References (Oculus Hand R)")]
        public Transform wrist;
        public Transform[] thumbBones;   // 0, 1, 2, 3
        public Transform[] indexBones;   // 1, 2, 3
        public Transform[] middleBones;  // 1, 2, 3
        public Transform[] ringBones;    // 1, 2, 3
        public Transform[] pinkyBones;   // 0, 1, 2, 3

        [Header("Rotation Settings")]
        [Tooltip("指を曲げた時の最大回転角度")]
        public float maxCurlAngle = 90f;

        // 初期回転を保持
        private Quaternion[] _thumbInitialRots;
        private Quaternion[] _indexInitialRots;
        private Quaternion[] _middleInitialRots;
        private Quaternion[] _ringInitialRots;
        private Quaternion[] _pinkyInitialRots;

        private void Start()
        {
            _inputSource = inputSourceComponent as IHandInputSource;
            if (_inputSource == null)
            {
                Debug.LogError("Input Source Component does not implement IHandInputSource!");
            }

            // 初期回転の保存
            _thumbInitialRots = SaveInitialRotations(thumbBones);
            _indexInitialRots = SaveInitialRotations(indexBones);
            _middleInitialRots = SaveInitialRotations(middleBones);
            _ringInitialRots = SaveInitialRotations(ringBones);
            _pinkyInitialRots = SaveInitialRotations(pinkyBones);
        }

        private void LateUpdate()
        {
            if (_inputSource == null) return;

            HandPoseData pose = _inputSource.GetHandPose();
            if (pose == null) return;

            // 各指の曲げを適用
            ApplyFingerCurl(thumbBones, _thumbInitialRots, pose.thumbBend, true);
            ApplyFingerCurl(indexBones, _indexInitialRots, pose.indexBend);
            ApplyFingerCurl(middleBones, _middleInitialRots, pose.middleBend);
            ApplyFingerCurl(ringBones, _ringInitialRots, pose.ringBend);
            ApplyFingerCurl(pinkyBones, _pinkyInitialRots, pose.pinkyBend);

            // 手首の位置・回転オフセット（必要に応じて）
            if (wrist != null)
            {
                // ここでは入力をそのまま加算する簡易的な実装
                // transform.localPosition = pose.wristPositionOffset;
                // transform.localRotation = Quaternion.Euler(pose.wristRotationOffset);
            }
        }

        private Quaternion[] SaveInitialRotations(Transform[] bones)
        {
            if (bones == null) return null;
            Quaternion[] rots = new Quaternion[bones.Length];
            for (int i = 0; i < bones.Length; i++)
            {
                if (bones[i] != null) rots[i] = bones[i].localRotation;
            }
            return rots;
        }

        private void ApplyFingerCurl(Transform[] bones, Quaternion[] initialRots, float bend, bool isThumb = false)
        {
            if (bones == null || initialRots == null) return;

            for (int i = 0; i < bones.Length; i++)
            {
                if (bones[i] == null) continue;

                // Oculus Handのモデルは、通常ローカルX軸やZ軸で曲がります
                // ここでは単純化のため、特定の軸（例: X軸）で曲げる実装にしています
                // 実際のアセットに合わせて調整が必要な場合があります
                float angle = bend * maxCurlAngle;
                
                // 親指と他の指で曲がる方向が異なる場合があるため調整
                Vector3 axis = isThumb ? Vector3.forward : Vector3.forward; 
                // 前回の調査結果から、OculusHand_Rのボーンは local Euler(0, 0, angle) 付近で曲がる傾向にあります
                
                bones[i].localRotation = initialRots[i] * Quaternion.Euler(0, 0, angle);
            }
        }
    }
}
