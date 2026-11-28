import { useEffect, useRef, useState } from "react";
import { Button, LayoutChangeEvent, StyleSheet, Text, TextInput, View } from "react-native";
import { CameraView, useCameraPermissions } from "expo-camera";
import * as Speech from "expo-speech";
import { DEFAULT_URL, sendFrame, turn, type DetectedObject } from "./src/api";

const FRAME_INTERVAL_MS = 500; // about 2 frames per second: live enough without a native dev build

function newSessionId(): string {
  return `m-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export default function App() {
  const camera = useRef<CameraView>(null);
  const [permission, requestPermission] = useCameraPermissions();
  const [url, setUrl] = useState(DEFAULT_URL);
  const [message, setMessage] = useState("");
  const [answer, setAnswer] = useState("");
  const [detections, setDetections] = useState<DetectedObject[]>([]);
  const [evidenceIds, setEvidenceIds] = useState<string[] | null>(null);
  const [stage, setStage] = useState({ width: 0, height: 0 });
  const [busy, setBusy] = useState(false);
  const [streaming, setStreaming] = useState(false);

  const sessionId = useRef<string | null>(null);
  if (!sessionId.current) sessionId.current = newSessionId();
  const cameraReady = useRef(false);
  const uploading = useRef(false);
  const frameSize = useRef({ width: 1, height: 1 });

  // Keep the camera live. Frames are pushed to the backend; only an observe tool
  // call will ever write one to disk or the graph.
  useEffect(() => {
    if (!permission?.granted) return;
    let active = true;
    const timer = setInterval(async () => {
      if (!active || uploading.current || !cameraReady.current || !camera.current) return;
      uploading.current = true;
      try {
        const photo = await camera.current.takePictureAsync({ quality: 0.85 });
        frameSize.current = { width: photo.width || 1, height: photo.height || 1 };
        await sendFrame(url, sessionId.current!, photo.uri);
        setStreaming(true);
      } catch {
        setStreaming(false);
      } finally {
        uploading.current = false;
      }
    }, FRAME_INTERVAL_MS);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [permission?.granted, url]);

  // Boxes fade rather than sitting on a moving scene forever.
  useEffect(() => {
    if (!evidenceIds?.length) return;
    const timer = setTimeout(() => setEvidenceIds([]), 5000);
    return () => clearTimeout(timer);
  }, [evidenceIds]);

  // CameraView uses resizeMode="contain", so normalised boxes map onto the live
  // frame with a simple letterbox offset instead of a crop.
  function boxStyle(d: DetectedObject) {
    if (!stage.width || !stage.height) {
      return {
        left: `${d.box.x * 100}%`,
        top: `${d.box.y * 100}%`,
        width: `${d.box.w * 100}%`,
        height: `${d.box.h * 100}%`,
      };
    }
    const { width: frameWidth, height: frameHeight } = frameSize.current;
    const scale = Math.min(stage.width / frameWidth, stage.height / frameHeight);
    const width = frameWidth * scale;
    const height = frameHeight * scale;
    const offsetX = (stage.width - width) / 2;
    const offsetY = (stage.height - height) / 2;
    return {
      left: offsetX + d.box.x * width,
      top: offsetY + d.box.y * height,
      width: d.box.w * width,
      height: d.box.h * height,
    };
  }

  const visible = evidenceIds
    ? detections.filter((d) => evidenceIds.includes(d.id))
    : detections;

  async function send() {
    if (busy) return;
    setBusy(true);
    setEvidenceIds(null);
    try {
      // No capture on Send: Luma uses the newest frame already streaming in.
      const result = await turn(url, message.trim() || "what do you see?", sessionId.current!);
      setAnswer(result.answer);
      setDetections(result.detections || []);
      setEvidenceIds(result.evidence_ids ?? []);
      await Speech.speak(result.answer, { language: "en" });
    } catch (error) {
      const text = `Couldn't reach Luma. ${String(error)}`;
      setAnswer(text);
      setDetections([]);
      setEvidenceIds([]);
      await Speech.speak(text);
    } finally {
      setBusy(false);
    }
  }

  function onStageLayout(event: LayoutChangeEvent) {
    const { width, height } = event.nativeEvent.layout;
    setStage({ width, height });
  }

  if (!permission) return <View style={styles.center} />;
  if (!permission.granted) {
    return (
      <View style={styles.center}>
        <Text style={styles.text}>Luma needs camera access to see for you.</Text>
        <Button title="Allow camera" onPress={requestPermission} />
      </View>
    );
  }

  return (
    <View style={styles.container}>
      <View style={styles.cameraWrap} onLayout={onStageLayout}>
        <CameraView
          ref={camera}
          style={styles.camera}
          facing="back"
          resizeMode="contain"
          onCameraReady={() => { cameraReady.current = true; }}
        />
        <View style={styles.overlay} pointerEvents="none">
          {visible.map((d) => (
            <View key={d.id} style={[styles.box, boxStyle(d)]}>
              <Text style={styles.label}>
                {d.label} {Math.round(d.confidence * 100)}%
              </Text>
            </View>
          ))}
        </View>
      </View>
      <View style={styles.panel}>
        <Text style={styles.status}>
          {streaming ? "● Live — Luma is watching" : "○ Connecting to camera…"}
        </Text>
        <TextInput
          style={styles.input}
          value={url}
          onChangeText={setUrl}
          autoCapitalize="none"
          autoCorrect={false}
          placeholder="Luma server URL"
          placeholderTextColor="#777"
        />
        <TextInput
          style={styles.input}
          value={message}
          onChangeText={setMessage}
          placeholder="Ask Luma…"
          placeholderTextColor="#777"
        />
        <Button title={busy ? "Working…" : "Send"} onPress={send} disabled={busy} />
        <Text style={styles.answer} accessibilityLiveRegion="polite">
          {answer}
        </Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: "#000" },
  cameraWrap: { flex: 1, position: "relative", backgroundColor: "#000" },
  camera: { position: "absolute", top: 0, left: 0, right: 0, bottom: 0 },
  overlay: { position: "absolute", top: 0, left: 0, right: 0, bottom: 0 },
  box: { position: "absolute", borderWidth: 2, borderColor: "#00e5ff" },
  label: {
    position: "absolute", top: -20, left: 0,
    backgroundColor: "#00e5ff", color: "#001018", fontSize: 12,
  },
  panel: { padding: 16, gap: 10, backgroundColor: "#111" },
  status: { color: "#00e5ff", fontSize: 13 },
  input: {
    borderWidth: 1,
    borderColor: "#444",
    borderRadius: 8,
    padding: 10,
    color: "#fff",
  },
  answer: { color: "#fff", fontSize: 18, minHeight: 60 },
  center: { flex: 1, alignItems: "center", justifyContent: "center", padding: 24, gap: 16 },
  text: { color: "#fff", fontSize: 18, textAlign: "center" },
});
