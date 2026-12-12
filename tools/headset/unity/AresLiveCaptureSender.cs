using System;
using System.Collections.Concurrent;
using System.Globalization;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Rendering;

namespace Ares.Capture
{
    /// <summary>
    /// Drop-in Meta Quest 3 direct-to-ARES volumetric video sender.
    ///
    /// Streams live passthrough RGB frames, exact Unity camera poses, optional metric environment
    /// depth (uint16 mm), and optional nLode neural depth (ZipDepth u8) + person mask (YOLO26n-seg u8)
    /// to the PC live capture bridge (`npm run capture:bridge`) over USB (`adb reverse tcp:8765 tcp:8765`)
    /// or LAN/Tailscale.
    ///
    /// Design notes:
    /// - Uses non-blocking <see cref="AsyncGPUReadback"/> so the headset render loop never stalls.
    /// - Serializes binary envelopes (`[u32 hdrLen][JSON][payloads]`) on a dedicated background task
    ///   with latest-frame drop-oldest backpressure to keep passthrough at 72/90 fps.
    /// - Sends raw Unity poses (`unityPose: { position, quatXYZW }`); the ARES capture bridge performs
    ///   exact left-handed Unity -> right-handed +Y-up ARES OpenCV camera conversion server-side.
    /// </summary>
    public class AresLiveCaptureSender : MonoBehaviour
    {
        [Header("Bridge Connection (adb reverse tcp:8765 tcp:8765 -> 127.0.0.1)")]
        public string bridgeBaseUrl = "http://127.0.0.1:8765";
        public string sessionName = "quest3-live";

        [Header("Stream Settings")]
        [Range(5, 60)]
        public int targetFps = 30;
        public int gopLength = 30;
        public Vector2Int captureResolution = new Vector2Int(384, 384);
        public int textureAtlasSize = 512;
        public int meshGridSize = 128;
        public float nearMeters = 0.25f;
        public float farMeters = 4.2f;
        [Tooltip("True for stationary single-camera I+P sheets; false for moving headset or dual-camera Quest + S26 Ultra.")]
        public bool useSheets = false;
        [Tooltip("Save per-frame poses, 16-bit mm depth, and masks alongside .ares for HQ offline mastering.")]
        public bool saveCaptureAssist = true;
        [Tooltip("Flip GPU texture vertically (Unity GPU readback is bottom-up; ARES expects top-down).")]
        public bool flipVertical = true;

        [Header("Status (Read-Only)")]
        [SerializeField] private bool _sessionActive;
        [SerializeField] private int _framesSent;
        [SerializeField] private int _framesDropped;
        [SerializeField] private string _lastResponse = "";

        public bool SessionActive => _sessionActive;
        public int FramesSent => _framesSent;
        public int FramesDropped => _framesDropped;
        public string LastResponse => _lastResponse;

        private HttpClient _http;
        private RenderTexture _readbackRT;
        private bool _readbackInFlight;
        private double _nextCaptureTime;
        private readonly ConcurrentQueue<byte[]> _outbound = new ConcurrentQueue<byte[]>();
        private CancellationTokenSource _cts;
        private Task _worker;
        private const int MaxQueuedFrames = 2;

        private void Awake()
        {
            _http = new HttpClient { Timeout = TimeSpan.FromSeconds(15) };
            _cts = new CancellationTokenSource();
            _worker = Task.Run(() => SendLoopAsync(_cts.Token));
        }

        private void OnDestroy()
        {
            _cts?.Cancel();
            try { _worker?.Wait(500); } catch { /* shutting down */ }
            _cts?.Dispose();
            _http?.Dispose();
            if (_readbackRT != null)
            {
                _readbackRT.Release();
                Destroy(_readbackRT);
                _readbackRT = null;
            }
        }

        /// <summary>Start a new live .ares recording session on the capture bridge.</summary>
        public async Task<bool> StartSessionAsync(string customName = null, bool replaceExisting = true)
        {
            string name = string.IsNullOrWhiteSpace(customName)
                ? $"{sessionName}-{DateTimeOffset.UtcNow.ToUnixTimeSeconds()}"
                : customName;
            string json = string.Format(
                CultureInfo.InvariantCulture,
                "{{\"name\":\"{0}\",\"fps\":{1},\"gopLength\":{2},\"texSize\":{3},\"gridW\":{4},\"gridH\":{5},\"near\":{6},\"far\":{7},\"sheets\":{8},\"assist\":{9},\"replace\":{10}}}",
                EscapeJson(name), targetFps, gopLength, textureAtlasSize, meshGridSize, meshGridSize,
                nearMeters, farMeters, useSheets ? "true" : "false", saveCaptureAssist ? "true" : "false",
                replaceExisting ? "true" : "false"
            );
            string resp = await PostJsonAsync("/live/start", json);
            _lastResponse = resp;
            _framesSent = 0;
            _framesDropped = 0;
            _sessionActive = resp.Contains("\"ok\":true");
            return _sessionActive;
        }

        /// <summary>
        /// 1-second zero-checkerboard co-calibration for a paired Galaxy S26 Ultra phone:
        /// pass the 4 corners of the calibration marker displayed on the phone's screen in Unity
        /// world coordinates (metres), plus optional rear-camera lens offset in screen axes.
        /// </summary>
        public async Task<string> CalibratePhoneScreenTagAsync(
            Vector3 unityTopLeft,
            Vector3 unityTopRight,
            Vector3 unityBottomRight,
            Vector3 unityBottomLeft,
            Vector3 lensOffsetMeters = default,
            bool cameraFacesScreen = false)
        {
            // Unity left-handed (x, y, z) -> ARES right-handed +Y-up (x, y, -z)
            string F3(Vector3 v) => string.Format(CultureInfo.InvariantCulture, "[{0:F6},{1:F6},{2:F6}]", v.x, v.y, -v.z);
            string Off3(Vector3 v) => string.Format(CultureInfo.InvariantCulture, "[{0:F6},{1:F6},{2:F6}]", v.x, v.y, v.z);
            string json = string.Format(
                CultureInfo.InvariantCulture,
                "{{\"topLeft\":{0},\"topRight\":{1},\"bottomRight\":{2},\"bottomLeft\":{3},\"lensOffsetMeters\":{4},\"cameraFacesScreen\":{5}}}",
                F3(unityTopLeft), F3(unityTopRight), F3(unityBottomRight), F3(unityBottomLeft),
                Off3(lensOffsetMeters), cameraFacesScreen ? "true" : "false"
            );
            string resp = await PostJsonAsync("/live/calibrate-tag", json);
            _lastResponse = resp;
            return resp;
        }

        /// <summary>Forward an nLode ping/pong clock exchange to align paired phone timestamps.</summary>
        public async Task<string> SendClockSampleAsync(double tSendMs, double tPhoneMs, double tRecvMs)
        {
            string json = string.Format(
                CultureInfo.InvariantCulture,
                "{{\"tSendMs\":{0:F3},\"tPhoneMs\":{1:F3},\"tRecvMs\":{2:F3}}}",
                tSendMs, tPhoneMs, tRecvMs
            );
            return await PostJsonAsync("/live/clock-sample", json);
        }

        /// <summary>
        /// Non-blocking GPU readback of a Quest PassthroughCameraAccess texture paired with its
        /// exact MRUK camera pose and optional environment depth / nLode neural outputs.
        /// Call from LateUpdate whenever <c>PassthroughCameraAccess.IsUpdatedThisFrame</c> is true.
        /// </summary>
        public void CaptureFromTexture(
            Texture sourceTexture,
            Vector3 unityCamPos,
            Quaternion unityCamRot,
            float fx,
            float fy,
            float cx,
            float cy,
            ushort[] metricDepthMm = null,
            int depthW = 0,
            int depthH = 0,
            byte[] neuralDepthU8 = null,
            byte[] maskU8 = null,
            int maskW = 0,
            int maskH = 0,
            double timestampMs = -1)
        {
            if (!_sessionActive || sourceTexture == null || _readbackInFlight) return;
            double now = Time.realtimeSinceStartupAsDouble;
            if (now < _nextCaptureTime) return;
            _nextCaptureTime = now + (1.0 / Math.Max(1, targetFps));

            int w = Mathf.Max(32, captureResolution.x);
            int h = Mathf.Max(32, captureResolution.y);
            if (_readbackRT == null || _readbackRT.width != w || _readbackRT.height != h)
            {
                if (_readbackRT != null) { _readbackRT.Release(); Destroy(_readbackRT); }
                _readbackRT = new RenderTexture(w, h, 0, RenderTextureFormat.ARGB32) { name = "AresLiveReadbackRT" };
                _readbackRT.Create();
            }

            Graphics.Blit(sourceTexture, _readbackRT);
            _readbackInFlight = true;
            double ts = timestampMs >= 0 ? timestampMs : now * 1000.0;

            // Scale intrinsics from sourceTexture dimensions into readback dimensions.
            float sx = (float)w / Mathf.Max(1, sourceTexture.width);
            float sy = (float)h / Mathf.Max(1, sourceTexture.height);
            float sFx = fx * sx, sFy = fy * sy, sCx = cx * sx, sCy = cy * sy;

            // Defensive copies for async completion.
            byte[] metricBytes = metricDepthMm != null ? UShortArrayToBytes(metricDepthMm) : null;
            byte[] neuralCopy = neuralDepthU8 != null ? (byte[])neuralDepthU8.Clone() : null;
            byte[] maskCopy = maskU8 != null ? (byte[])maskU8.Clone() : null;
            int dW = depthW > 0 ? depthW : w;
            int dH = depthH > 0 ? depthH : h;
            int mW = maskW > 0 ? maskW : dW;
            int mH = maskH > 0 ? maskH : dH;

            AsyncGPUReadback.Request(_readbackRT, 0, TextureFormat.RGBA32, req =>
            {
                _readbackInFlight = false;
                if (req.hasError || !_sessionActive) return;

                NativeArray<byte> rgba = req.GetData<byte>();
                byte[] rgb = new byte[w * h * 3];
                for (int y = 0; y < h; y++)
                {
                    int srcY = flipVertical ? (h - 1 - y) : y;
                    int srcRow = srcY * w * 4;
                    int dstRow = y * w * 3;
                    for (int x = 0; x < w; x++)
                    {
                        int s = srcRow + x * 4;
                        int d = dstRow + x * 3;
                        rgb[d] = rgba[s];
                        rgb[d + 1] = rgba[s + 1];
                        rgb[d + 2] = rgba[s + 2];
                    }
                }

                EnqueueFrame(
                    rgb, w, h, unityCamPos, unityCamRot, sFx, sFy, sCx, sCy,
                    metricBytes, dW, dH, neuralCopy, maskCopy, mW, mH, ts
                );
            });
        }

        /// <summary>Pack and enqueue one binary frame envelope for immediate background POST.</summary>
        public void EnqueueFrame(
            byte[] rgb24,
            int rgbW,
            int rgbH,
            Vector3 unityCamPos,
            Quaternion unityCamRot,
            float fx,
            float fy,
            float cx,
            float cy,
            byte[] metricDepthU16Bytes = null,
            int depthW = 0,
            int depthH = 0,
            byte[] neuralDepthU8 = null,
            byte[] maskU8 = null,
            int maskW = 0,
            int maskH = 0,
            double timestampMs = 0)
        {
            if (!_sessionActive || rgb24 == null) return;
            while (_outbound.Count >= MaxQueuedFrames && _outbound.TryDequeue(out _))
            {
                Interlocked.Increment(ref _framesDropped);
            }

            int dW = depthW > 0 ? depthW : rgbW;
            int dH = depthH > 0 ? depthH : rgbH;
            int mW = maskW > 0 ? maskW : dW;
            int mH = maskH > 0 ? maskH : dH;

            var sb = new StringBuilder(384);
            sb.Append("{\"timestampMs\":").Append(timestampMs.ToString("F3", CultureInfo.InvariantCulture));
            sb.Append(",\"primary\":{\"id\":\"quest3-pca\"");
            sb.AppendFormat(
                CultureInfo.InvariantCulture,
                ",\"intrinsics\":{{\"width\":{0},\"height\":{1},\"fx\":{2:F4},\"fy\":{3:F4},\"cx\":{4:F4},\"cy\":{5:F4}}}",
                rgbW, rgbH, fx, fy, cx, cy
            );
            sb.AppendFormat(
                CultureInfo.InvariantCulture,
                ",\"unityPose\":{{\"position\":[{0:F6},{1:F6},{2:F6}],\"quatXYZW\":[{3:F6},{4:F6},{5:F6},{6:F6}]}}",
                unityCamPos.x, unityCamPos.y, unityCamPos.z,
                unityCamRot.x, unityCamRot.y, unityCamRot.z, unityCamRot.w
            );
            sb.AppendFormat(
                CultureInfo.InvariantCulture,
                ",\"rgbWidth\":{0},\"rgbHeight\":{1},\"rgbBytes\":{2},\"depthWidth\":{3},\"depthHeight\":{4}",
                rgbW, rgbH, rgb24.Length, dW, dH
            );
            if (metricDepthU16Bytes != null && metricDepthU16Bytes.Length > 0)
            {
                sb.AppendFormat(CultureInfo.InvariantCulture, ",\"metricDepthFormat\":\"u16mm\",\"metricDepthBytes\":{0}", metricDepthU16Bytes.Length);
            }
            if (neuralDepthU8 != null && neuralDepthU8.Length > 0)
            {
                sb.AppendFormat(CultureInfo.InvariantCulture, ",\"neuralDepthFormat\":\"u8\",\"neuralDepthBytes\":{0}", neuralDepthU8.Length);
            }
            if (maskU8 != null && maskU8.Length > 0)
            {
                sb.AppendFormat(CultureInfo.InvariantCulture, ",\"maskWidth\":{0},\"maskHeight\":{1},\"maskBytes\":{2}", mW, mH, maskU8.Length);
            }
            sb.Append("}}");

            byte[] hdr = Encoding.UTF8.GetBytes(sb.ToString());
            int total = 4 + hdr.Length + rgb24.Length
                + (metricDepthU16Bytes?.Length ?? 0)
                + (neuralDepthU8?.Length ?? 0)
                + (maskU8?.Length ?? 0);
            byte[] packet = new byte[total];

            packet[0] = (byte)(hdr.Length & 0xFF);
            packet[1] = (byte)((hdr.Length >> 8) & 0xFF);
            packet[2] = (byte)((hdr.Length >> 16) & 0xFF);
            packet[3] = (byte)((hdr.Length >> 24) & 0xFF);
            int off = 4;
            Buffer.BlockCopy(hdr, 0, packet, off, hdr.Length); off += hdr.Length;
            Buffer.BlockCopy(rgb24, 0, packet, off, rgb24.Length); off += rgb24.Length;
            if (metricDepthU16Bytes != null && metricDepthU16Bytes.Length > 0)
            {
                Buffer.BlockCopy(metricDepthU16Bytes, 0, packet, off, metricDepthU16Bytes.Length); off += metricDepthU16Bytes.Length;
            }
            if (neuralDepthU8 != null && neuralDepthU8.Length > 0)
            {
                Buffer.BlockCopy(neuralDepthU8, 0, packet, off, neuralDepthU8.Length); off += neuralDepthU8.Length;
            }
            if (maskU8 != null && maskU8.Length > 0)
            {
                Buffer.BlockCopy(maskU8, 0, packet, off, maskU8.Length);
            }

            _outbound.Enqueue(packet);
        }

        /// <summary>Drain pending frames and finalize the `.ares` clip on the PC bridge.</summary>
        public async Task<string> FinishSessionAsync()
        {
            _sessionActive = false;
            int waitMs = 0;
            while (!_outbound.IsEmpty && waitMs < 4000)
            {
                await Task.Delay(25);
                waitMs += 25;
            }
            string resp = await PostJsonAsync("/live/finish", "{}");
            _lastResponse = resp;
            return resp;
        }

        private async Task SendLoopAsync(CancellationToken ct)
        {
            while (!ct.IsCancellationRequested)
            {
                if (!_outbound.TryDequeue(out byte[] packet))
                {
                    try { await Task.Delay(4, ct); } catch (TaskCanceledException) { break; }
                    continue;
                }
                try
                {
                    using var content = new ByteArrayContent(packet);
                    content.Headers.ContentType = new MediaTypeHeaderValue("application/octet-stream");
                    using var resp = await _http.PostAsync(bridgeBaseUrl.TrimEnd('/') + "/live/frame", content, ct);
                    _lastResponse = await resp.Content.ReadAsStringAsync();
                    if (resp.IsSuccessStatusCode) Interlocked.Increment(ref _framesSent);
                }
                catch (Exception ex) when (!ct.IsCancellationRequested)
                {
                    _lastResponse = "error: " + ex.Message;
                }
            }
        }

        private async Task<string> PostJsonAsync(string path, string json)
        {
            using var content = new StringContent(json, Encoding.UTF8, "application/json");
            using var resp = await _http.PostAsync(bridgeBaseUrl.TrimEnd('/') + path, content);
            return await resp.Content.ReadAsStringAsync();
        }

        private static byte[] UShortArrayToBytes(ushort[] data)
        {
            byte[] outBytes = new byte[data.Length * 2];
            Buffer.BlockCopy(data, 0, outBytes, 0, outBytes.Length);
            return outBytes;
        }

        private static string EscapeJson(string s) =>
            (s ?? "").Replace("\\", "\\\\").Replace("\"", "\\\"");
    }
}
