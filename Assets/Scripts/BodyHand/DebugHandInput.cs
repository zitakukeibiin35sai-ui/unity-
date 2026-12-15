using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace BodyHandControl
{
    /// <summary>
    /// 新しい Input System に対応したデバッグ用手の入力ソース
    /// </summary>
    public class DebugHandInput : MonoBehaviour, IHandInputSource
    {
        [Header("Debug Pose Control")]
        public HandPoseData debugPose;

        [Header("Keyboard Controls (Hold key to bend)")]
        public bool useKeyboard = true;

        [Range(0.1f, 10f)] public float changeSpeed = 5f;

        private void Update()
        {
            if (!useKeyboard) return;

            bool thumbPressed = false;
            bool indexPressed = false;
            bool middlePressed = false;
            bool ringPressed = false;
            bool pinkyPressed = false;

#if ENABLE_INPUT_SYSTEM
            var keyboard = Keyboard.current;
            if (keyboard != null)
            {
                thumbPressed = keyboard.spaceKey.isPressed;
                indexPressed = keyboard.digit1Key.isPressed;
                middlePressed = keyboard.digit2Key.isPressed;
                ringPressed = keyboard.digit3Key.isPressed;
                pinkyPressed = keyboard.digit4Key.isPressed;
            }
#else
            // フォールバック（レガシーインプットが有効な場合）
            thumbPressed = Input.GetKey(KeyCode.Space);
            indexPressed = Input.GetKey(KeyCode.Alpha1);
            middlePressed = Input.GetKey(KeyCode.Alpha2);
            ringPressed = Input.GetKey(KeyCode.Alpha3);
            pinkyPressed = Input.GetKey(KeyCode.Alpha4);
#endif

            UpdateBendValue(ref debugPose.thumbBend, thumbPressed);
            UpdateBendValue(ref debugPose.indexBend, indexPressed);
            UpdateBendValue(ref debugPose.middleBend, middlePressed);
            UpdateBendValue(ref debugPose.ringBend, ringPressed);
            UpdateBendValue(ref debugPose.pinkyBend, pinkyPressed);
        }

        private void UpdateBendValue(ref float value, bool isPressed)
        {
            float target = isPressed ? 1.0f : 0.0f;
            value = Mathf.MoveTowards(value, target, Time.deltaTime * changeSpeed);
        }

        public HandPoseData GetHandPose()
        {
            return debugPose;
        }
    }
}
