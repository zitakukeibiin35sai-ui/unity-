
using UnityEngine;

public class RightHandFollowController : MonoBehaviour
{
    // 位置の基準となるTrackingSpace
    [SerializeField]
    private Transform trackingSpace;

    // 手の位置・回転の微調整用
    [SerializeField]
    private Vector3 positionOffset = Vector3.zero;

    [SerializeField]
    private Vector3 rotationOffset = Vector3.zero;

    private void LateUpdate()
    {
        // TrackingSpaceが設定されていなければ処理しない
        if (trackingSpace == null)
        {
            return;
        }

        // 右コントローラーが追跡されているか確認
        if (!OVRInput.GetControllerPositionTracked(
                OVRInput.Controller.RTouch) ||
            !OVRInput.GetControllerOrientationTracked(
                OVRInput.Controller.RTouch))
        {
            return;
        }

        // 右コントローラーの位置と回転を取得
        Vector3 controllerPosition =
            OVRInput.GetLocalControllerPosition(
                OVRInput.Controller.RTouch);

        Quaternion controllerRotation =
            OVRInput.GetLocalControllerRotation(
                OVRInput.Controller.RTouch);

        // TrackingSpaceの座標からUnityのワールド座標に変換
        transform.position =
            trackingSpace.TransformPoint(
                controllerPosition + positionOffset);

        transform.rotation =
            trackingSpace.rotation
            * controllerRotation
            * Quaternion.Euler(rotationOffset);
    }
}

