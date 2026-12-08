using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;
using System.Text;
using UnityEngine;

public class SkeletonUdpReceiverV2 : MonoBehaviour
{
    // 【Inspectorで設定】v2_skeleton_selector.pyの --unity-port と一致。V1とは別ポート。
    public int listenPort = 5007;
    public float staleSeconds = 1.0f;
    // 【表示だけの倍率】校正された長さ・受信データそのものは変更しない。
    public float displayScale = 1.0f;
    public float pointRadius = 0.025f;
    public float lineWidth = 0.015f;
    public bool showStatus = true;

    public SkeletonPacket Latest { get; private set; }
    public bool IsFresh
    {
        get { return Latest != null && Time.realtimeSinceStartup - receivedAt < staleSeconds; }
    }

    private static readonly string[] NodeNames = {
        "hip_center", "shoulder_center", "left_hip", "right_hip", "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow", "left_wrist", "right_wrist",
        "left_knee", "right_knee", "left_ankle", "right_ankle"
    };
    private static readonly string[] BoneNames = {
        "torso", "left_hip_offset", "right_hip_offset", "left_shoulder_offset", "right_shoulder_offset",
        "left_upper_arm", "right_upper_arm", "left_forearm", "right_forearm",
        "left_thigh", "right_thigh", "left_shin", "right_shin"
    };
    private static readonly int[] Parents = { 0, 0, 0, 1, 1, 4, 5, 6, 7, 2, 3, 10, 11 };
    private static readonly int[] Children = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 };
    private readonly Queue<string> retiredSessions = new Queue<string>();
    private UdpClient client;
    private GameObject visualRoot;
    private GameObject[] points;
    private LineRenderer[] lines;
    private Material material;
    private float receivedAt;

    private static bool Finite(float value)
    {
        return !float.IsNaN(value) && !float.IsInfinity(value);
    }

    private void OnEnable()
    {
        if (listenPort < 1 || listenPort > 65535 || !Finite(staleSeconds) || staleSeconds <= 0 ||
            !Finite(displayScale) || displayScale <= 0 || !Finite(pointRadius) || pointRadius <= 0 ||
            !Finite(lineWidth) || lineWidth <= 0)
        {
            Debug.LogError("V2のポート・表示設定が不正です。", this);
            enabled = false;
            return;
        }
        Shader shader = Shader.Find("Sprites/Default");
        if (shader == null)
        {
            Debug.LogError("骨格表示用のSprites/Defaultシェーダーがありません。", this);
            enabled = false;
            return;
        }
        try
        {
            client = new UdpClient(listenPort);
            client.Client.Blocking = false;
        }
        catch (SocketException error)
        {
            Debug.LogError("V2受信ポートを開けません: " + error.Message, this);
            enabled = false;
            return;
        }
        material = new Material(shader);
        material.color = new Color(0.2f, 0.85f, 1.0f);
        visualRoot = new GameObject("V2 skeleton");
        visualRoot.transform.SetParent(transform, false);
        points = new GameObject[NodeNames.Length];
        lines = new LineRenderer[BoneNames.Length];
        for (int i = 0; i < points.Length; i++)
        {
            points[i] = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            points[i].name = NodeNames[i];
            points[i].transform.SetParent(visualRoot.transform, false);
            points[i].transform.localScale = Vector3.one * pointRadius * 2;
            points[i].GetComponent<Renderer>().sharedMaterial = material;
            Destroy(points[i].GetComponent<Collider>());
            points[i].SetActive(false);
        }
        for (int i = 0; i < lines.Length; i++)
        {
            GameObject obj = new GameObject(BoneNames[i]);
            obj.transform.SetParent(visualRoot.transform, false);
            lines[i] = obj.AddComponent<LineRenderer>();
            lines[i].sharedMaterial = material;
            lines[i].useWorldSpace = false;
            lines[i].positionCount = 2;
            lines[i].startWidth = lines[i].endWidth = lineWidth;
            lines[i].enabled = false;
        }
        Debug.Log("V2骨格をUDP " + listenPort + "で受信します。", this);
    }

    private static bool ValidPacket(SkeletonPacket packet)
    {
        if (packet == null || packet.protocol != "fixed_skeleton_v2" || packet.schema_version != 3 ||
            packet.coordinate_space != "body_relative" || packet.session_id == null ||
            packet.session_id.Length != 32 || packet.seq < 0 || packet.status == null ||
            double.IsNaN(packet.t) || double.IsInfinity(packet.t) ||
            packet.points == null || packet.points.Length != NodeNames.Length ||
            packet.bones == null || packet.bones.Length != BoneNames.Length)
            return false;
        foreach (char c in packet.session_id)
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
                return false;
        bool anyBone = false;
        for (int i = 0; i < packet.points.Length; i++)
        {
            PointData p = packet.points[i];
            if (p == null || p.name != NodeNames[i] || !Finite(p.x) || !Finite(p.y) || !Finite(p.z) ||
                Mathf.Abs(p.x) > 20 || Mathf.Abs(p.y) > 20 || Mathf.Abs(p.z) > 20 ||
                !Finite(p.confidence) || p.confidence < 0 || p.confidence > 1 ||
                p.reason == null || p.source_cam == null || (!packet.calibrated && p.valid))
                return false;
        }
        for (int i = 0; i < packet.bones.Length; i++)
        {
            BoneData b = packet.bones[i];
            if (b == null || b.name != BoneNames[i] || b.parent != Parents[i] || b.child != Children[i] ||
                !Finite(b.length) || !Finite(b.confidence) || !Finite(b.sample_age_ms) ||
                b.confidence < 0 || b.confidence > 1 || b.sample_age_ms < 0 ||
                b.reason == null || b.source_cam == null)
                return false;
            if (b.valid)
            {
                if (!packet.calibrated || !packet.points[b.parent].valid || !packet.points[b.child].valid ||
                    b.length < 0.01f || b.length > 2.5f)
                    return false;
                Vector3 a = Position(packet.points[b.parent]);
                Vector3 c = Position(packet.points[b.child]);
                if (Mathf.Abs(Vector3.Distance(a, c) - b.length) > 0.001f)
                    return false;
                anyBone = true;
            }
        }
        return packet.tracked == anyBone;
    }

    private static Vector3 Position(PointData point)
    {
        // V2は最初から体基準で右+X・上+Y・前+Z。V1のY反転は不要。
        return new Vector3(point.x, point.y, point.z);
    }

    private void Update()
    {
        if (client == null)
            return;
        try
        {
            for (int i = 0; i < 64 && client.Available > 0; i++)
            {
                IPEndPoint address = new IPEndPoint(IPAddress.Any, 0);
                byte[] bytes = client.Receive(ref address);
                SkeletonPacket packet;
                try
                {
                    packet = JsonUtility.FromJson<SkeletonPacket>(Encoding.UTF8.GetString(bytes));
                }
                catch (ArgumentException error)
                {
                    Debug.LogWarning("V2のJSONが不正: " + error.Message, this);
                    continue;
                }
                if (!ValidPacket(packet))
                {
                    Debug.LogWarning("V2の骨格パケットが不正です。", this);
                    continue;
                }
                if (retiredSessions.Contains(packet.session_id) ||
                    (Latest != null && Latest.session_id == packet.session_id && packet.seq <= Latest.seq))
                    continue;
                if (Latest != null && Latest.session_id != packet.session_id)
                {
                    retiredSessions.Enqueue(Latest.session_id);
                    if (retiredSessions.Count > 8)
                        retiredSessions.Dequeue();
                }
                Latest = packet;
                receivedAt = Time.realtimeSinceStartup;
            }
        }
        catch (SocketException error)
        {
            if (error.SocketErrorCode != SocketError.WouldBlock)
            {
                Debug.LogError("V2の受信に失敗: " + error.Message, this);
                enabled = false;
                return;
            }
        }
        bool visible = IsFresh && Latest.calibrated && Latest.tracked;
        for (int i = 0; i < points.Length; i++)
        {
            bool valid = visible && Latest.points[i].valid;
            points[i].SetActive(valid);
            if (valid)
                points[i].transform.localPosition = Position(Latest.points[i]) * displayScale;
        }
        for (int i = 0; i < lines.Length; i++)
        {
            bool valid = visible && Latest.bones[i].valid;
            lines[i].enabled = valid;
            if (valid)
            {
                BoneData bone = Latest.bones[i];
                lines[i].SetPosition(0, Position(Latest.points[bone.parent]) * displayScale);
                lines[i].SetPosition(1, Position(Latest.points[bone.child]) * displayScale);
            }
        }
    }

    public bool TryGetPoint(string name, out Vector3 position)
    {
        position = Vector3.zero;
        if (!IsFresh || !Latest.calibrated || !Latest.tracked)
            return false;
        foreach (PointData point in Latest.points)
        {
            if (point.name == name && point.valid)
            {
                position = Position(point);
                return true;
            }
        }
        return false;
    }

    private void OnGUI()
    {
        if (!showStatus)
            return;
        string status = !IsFresh ? "V2: 受信待ち／データ期限切れ" : "V2: " + Latest.status;
        GUI.Box(new Rect(10, 10, 900, 50), status);
    }

    private void OnDisable()
    {
        if (client != null)
        {
            client.Close();
            client = null;
        }
        if (visualRoot != null)
            Destroy(visualRoot);
        if (material != null)
            Destroy(material);
        visualRoot = null;
        material = null;
        Latest = null;
        retiredSessions.Clear();
    }

    [Serializable]
    public class SkeletonPacket
    {
        public string protocol, session_id, coordinate_space, status;
        public int schema_version;
        public long seq;
        public double t;
        public bool calibrated, tracked;
        public PointData[] points;
        public BoneData[] bones;
    }

    [Serializable]
    public class PointData
    {
        public string name, reason, source_cam;
        public float x, y, z, confidence;
        public bool valid;
    }

    [Serializable]
    public class BoneData
    {
        public string name, reason, source_cam;
        public int parent, child;
        public float length, confidence, sample_age_ms;
        public bool valid;
    }
}
