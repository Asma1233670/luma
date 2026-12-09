import { useEffect, useRef, useState } from "react";
import {
  AccessibilityInfo,
  AppState,
  Button,
  LayoutChangeEvent,
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  View,
  type DimensionValue,
} from "react-native";
import { CameraView, useCameraPermissions } from "expo-camera";
import * as Speech from "expo-speech";
import * as Haptics from "expo-haptics";
import {
  RecordingPresets,
  createAudioPlayer,
  requestRecordingPermissionsAsync,
  setAudioModeAsync,
  useAudioRecorder,
  useAudioRecorderState,
  type AudioPlayer,
} from "expo-audio";
import { DEFAULT_URL, sendFrame, voiceTurn, type DetectedObject } from "./src/api";

const FRAME_INTERVAL_MS = 500; // about 2 frames per second: live enough without a native dev build

// Voice is one tap per question: record, answer, stop. Silence ends the clip on
// its own; tapping again ends it early and the 15 s cap is a backstop. The audio
// goes straight to the omni model; the backend returns the words it heard.
const SILENCE_DB = -40;
const SILENCE_MS = 1200;
const MIN_SPEECH_MS = 700;
const MAX_RECORDING_MS = 15000;
const RELISTEN_DELAY_MS = 700;

// A stable object: the recorder is recreated if this identity changes each render.
const VOICE_RECORDING = {
  ...RecordingPresets.HIGH_QUALITY,
  isMeteringEnabled: true,
  numberOfChannels: 1,
  sampleRate: 16000,
};

type VoiceState = "idle" | "listening" | "thinking" | "speaking";

function newSessionId(): string {
  return `m-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

export default function App() {
  const camera = useRef<CameraView>(null);
  const [permission, requestPermission] = useCameraPermissions();
  const [url, setUrl] = useState(DEFAULT_URL);
  const [answer, setAnswer] = useState("");
  const [transcript, setTranscript] = useState("");
  const [detections, setDetections] = useState<DetectedObject[]>([]);
  const [evidenceIds, setEvidenceIds] = useState<string[] | null>(null);
  const [stage, setStage] = useState({ width: 0, height: 0 });
  const [streaming, setStreaming] = useState(false);
  const [voice, setVoice] = useState<VoiceState>("idle");

  const sessionId = useRef<string | null>(null);
  if (!sessionId.current) sessionId.current = newSessionId();
  const cameraReady = useRef(false);
  const uploading = useRef(false);
  const frameSize = useRef({ width: 1, height: 1 });

  const recorder = useAudioRecorder(VOICE_RECORDING);
  const recorderState = useAudioRecorderState(recorder, 100);
  const handsFree = useRef(false);
  const listeningRef = useRef(false);
  const silenceSince = useRef<number | null>(null);
  const misses = useRef(0);
  const relistenTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const finishRef = useRef<() => void>(() => {});
  const listenRef = useRef<() => void>(() => {});
  // Server speech: the same warm voice as the browser. The system voice is the
  // fallback when the clip cannot be loaded or played.
  const answerPlayer = useRef<AudioPlayer | null>(null);
  const answerSubscription = useRef<{ remove: () => void } | null>(null);
  const answerEpoch = useRef(0);
  const answerTimeout = useRef<ReturnType<typeof setTimeout> | null>(null);
  const systemVoice = useRef<string | null>(null);

  // The system voice is only the fallback, but prefer the best English one.
  useEffect(() => {
    let active = true;
    void Speech.getAvailableVoicesAsync()
      .then((voices) => {
        if (!active) return;
        const english = voices.filter((voice) => voice.language.toLowerCase().startsWith("en"));
        const best = english.find((voice) => voice.quality === "Enhanced")
          ?? english.find((voice) => /google/i.test(voice.name))
          ?? english[0];
        systemVoice.current = best?.identifier ?? null;
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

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
        if (!photo) return;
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
  function percent(value: number): DimensionValue {
    return `${value}%` as DimensionValue;
  }

  function boxStyle(d: DetectedObject) {
    if (!stage.width || !stage.height) {
      return {
        left: percent(d.box.x * 100),
        top: percent(d.box.y * 100),
        width: percent(d.box.w * 100),
        height: percent(d.box.h * 100),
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

  function clearRelisten() {
    if (relistenTimer.current) {
      clearTimeout(relistenTimer.current);
      relistenTimer.current = null;
    }
  }

  function speakSystem(text: string, onDone?: () => void) {
    Speech.speak(text, {
      language: "en",
      voice: systemVoice.current ?? undefined,
      rate: 0.98,
      pitch: 1.02,
      onDone,
      onStopped: () => setVoice("idle"),
      onError: () => setVoice("idle"),
    });
  }

  function stopAnswerAudio() {
    answerEpoch.current += 1;
    if (answerTimeout.current) {
      clearTimeout(answerTimeout.current);
      answerTimeout.current = null;
    }
    answerSubscription.current?.remove();
    answerSubscription.current = null;
    answerPlayer.current?.remove();
    answerPlayer.current = null;
  }

  function speakWithFallback(text: string, onDone: () => void) {
    const fallback = () => speakSystem(text, onDone);
    void speakServer(text, onDone, fallback);
  }

  async function speakServer(text: string, onDone: () => void, fallback: () => void) {
    const epoch = answerEpoch.current;
    const base = url.replace(/\/$/, "");
    try {
      const response = await fetch(`${base}/agent/tts`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      if (!response.ok) throw new Error(`speech ${response.status}`);
      const data = await response.json();
      if (!data.url) throw new Error("no speech url");
      if (epoch !== answerEpoch.current) return; // stopped while loading

      const clip = data.url.startsWith("http") ? data.url : `${base}${data.url}`;
      const player = createAudioPlayer(clip);
      answerPlayer.current = player;
      answerSubscription.current = player.addListener(
        "playbackStatusUpdate",
        (status) => {
          if (!status.didJustFinish || epoch !== answerEpoch.current) return;
          stopAnswerAudio();
          onDone();
        },
      );
      // Never leave the interface stuck on "speaking" if playback dies.
      answerTimeout.current = setTimeout(() => {
        if (epoch !== answerEpoch.current) return;
        stopAnswerAudio();
        onDone();
      }, 60000);
      player.play();
    } catch {
      if (epoch !== answerEpoch.current) return;
      stopAnswerAudio();
      fallback();
    }
  }

  async function startListening() {
    if (listeningRef.current) return;
    try {
      const mic = await requestRecordingPermissionsAsync();
      if (!mic.granted) {
        listeningRef.current = false;
        handsFree.current = false;
        setVoice("idle");
        const text = "Luma needs microphone access for voice.";
        setAnswer(text);
        speakSystem(text);
        return;
      }
      await setAudioModeAsync({
        allowsRecording: true,
        playsInSilentMode: true,
        shouldPlayInBackground: false,
      });
      await Speech.stop();
      stopAnswerAudio();
      await recorder.prepareToRecordAsync();
      recorder.record();
      listeningRef.current = true;
      silenceSince.current = null;
      setTranscript("");
      setVoice("listening");
      void Haptics.impactAsync(Haptics.ImpactFeedbackStyle.Medium).catch(() => {});
      AccessibilityInfo.announceForAccessibility("Listening. Tap to finish.");
    } catch (error) {
      listeningRef.current = false;
      handsFree.current = false;
      setVoice("idle");
      const text = `Couldn't start the microphone. ${String(error)}`;
      setAnswer(text);
      speakSystem(text);
    }
  }

  async function finishRecording() {
    if (!listeningRef.current) return;
    listeningRef.current = false;
    if (!recorder.isRecording) return;
    clearRelisten();
    setVoice("thinking");
    try {
      await recorder.stop();
      const uri = recorder.uri;
      if (!uri) throw new Error("No recording was captured.");
      await setAudioModeAsync({ allowsRecording: false, playsInSilentMode: true });
      const result = await voiceTurn(url, uri, sessionId.current!);
      const heard = (result.transcript || "").trim();
      const missed = heard === "";
      misses.current = missed ? misses.current + 1 : 0;

      // Silence (or Luma's own echo) is not a question. Do not answer it or
      // say "I didn't catch that" into an empty room: just listen again. After
      // two silent clips stop and wait for a tap.
      if (result.silent) {
        setTranscript("");
        setAnswer("");
        setDetections([]);
        setEvidenceIds([]);
        if (misses.current >= 2) {
          misses.current = 0;
          handsFree.current = false;
          setVoice("idle");
          return;
        }
        setVoice("idle");
        clearRelisten();
        relistenTimer.current = setTimeout(() => listenRef.current(), RELISTEN_DELAY_MS);
        return;
      }

      setTranscript(result.transcript);
      setAnswer(result.answer);
      setDetections(result.detections || []);
      setEvidenceIds(result.evidence_ids ?? []);
      setVoice("speaking");
      speakWithFallback(result.answer, () => {
        if (!handsFree.current) {
          setVoice("idle");
          return;
        }
        clearRelisten();
        relistenTimer.current = setTimeout(() => listenRef.current(), RELISTEN_DELAY_MS);
      });
    } catch (error) {
      const text = error instanceof Error ? error.message : String(error);
      const missed = text.toLowerCase().includes("didn't catch");
      misses.current = missed ? misses.current + 1 : 0;
      await setAudioModeAsync({ allowsRecording: false, playsInSilentMode: true });

      // In hands-free mode one miss is normal (a cough, a pause). Two in a row
      // stops the loop and asks for a tap, so Luma never records indefinitely.
      if (missed && handsFree.current && misses.current < 2) {
        setAnswer(text);
        setVoice("speaking");
        speakSystem(text, () => {
          clearRelisten();
          relistenTimer.current = setTimeout(() => listenRef.current(), RELISTEN_DELAY_MS);
        });
        return;
      }

      handsFree.current = false;
      setVoice("idle");
      setAnswer(text);
      speakSystem(text);
    }
  }

  function onTalk() {
    if (voice === "listening") {
      handsFree.current = false;
      clearRelisten();
      void finishRecording();
      return;
    }
    if (voice === "speaking") {
      handsFree.current = false;
      clearRelisten();
      stopAnswerAudio();
      void Speech.stop();
      setVoice("idle");
      return;
    }
    if (voice === "thinking") return;
    handsFree.current = true;
    misses.current = 0;
    void startListening();
  }

  finishRef.current = () => { void finishRecording(); };
  listenRef.current = () => { void startListening(); };

  // End the clip on silence, or at the hard cap.
  useEffect(() => {
    if (!listeningRef.current || voice !== "listening" || !recorderState.isRecording) return;
    if (recorderState.durationMillis >= MAX_RECORDING_MS) {
      finishRef.current();
      return;
    }
    if (recorderState.durationMillis < MIN_SPEECH_MS) return;

    const level = recorderState.metering ?? 0;
    if (level > SILENCE_DB) {
      silenceSince.current = null;
      return;
    }
    const now = Date.now();
    if (silenceSince.current === null) {
      silenceSince.current = now;
      return;
    }
    if (now - silenceSince.current >= SILENCE_MS) {
      silenceSince.current = null;
      finishRef.current();
    }
  }, [voice, recorderState.isRecording, recorderState.durationMillis, recorderState.metering]);

  // Leaving the app must never leave the microphone open.
  useEffect(() => {
    const subscription = AppState.addEventListener("change", (next) => {
      if (next === "active") return;
      listeningRef.current = false;
      handsFree.current = false;
      clearRelisten();
      stopAnswerAudio();
      void Speech.stop();
      if (recorder.isRecording) void recorder.stop();
      setVoice("idle");
    });
    return () => subscription.remove();
  }, [recorder]);

  useEffect(() => {
    return () => {
      if (relistenTimer.current) clearTimeout(relistenTimer.current);
      listeningRef.current = false;
      handsFree.current = false;
      stopAnswerAudio();
      void Speech.stop();
      if (recorder.isRecording) void recorder.stop();
    };
  }, [recorder]);

  function onStageLayout(event: LayoutChangeEvent) {
    const { width, height } = event.nativeEvent.layout;
    setStage({ width, height });
  }

  if (!permission) return <View style={styles.center} />;

  const cameraGranted = permission.granted;

  const talkLabel =
    voice === "listening" ? "Finish and ask"
    : voice === "speaking" ? "Stop speaking"
    : voice === "thinking" ? "Thinking…"
    : "Talk to Luma";

  const voiceStatus =
    voice === "listening" ? "Listening — speak now, then pause. Tap to finish."
    : voice === "thinking" ? "Thinking…"
    : voice === "speaking" ? "Speaking — tap to stop."
    : "";

  const talkDisabled = voice === "thinking";

  return (
    <View style={styles.container}>
      <View style={styles.cameraWrap} onLayout={onStageLayout}>
        {cameraGranted ? (
          <CameraView
            ref={camera}
            style={styles.camera}
            facing="back"
            {...({ resizeMode: "contain" } as object)}
            onCameraReady={() => { cameraReady.current = true; }}
          />
        ) : (
          <View style={styles.cameraOff}>
            <Text style={styles.cameraOffText}>Camera is off. Voice still works.</Text>
            <Button title="Enable camera" onPress={requestPermission} color="#00e5ff" />
          </View>
        )}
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
          {!cameraGranted
            ? "○ Camera off — voice still works"
            : streaming ? "● Live — Luma is watching" : "○ Connecting to camera…"}
        </Text>
        <Text style={styles.voiceStatus} accessibilityLiveRegion="polite">
          {voiceStatus}
        </Text>
        <Pressable
          onPress={onTalk}
          disabled={talkDisabled}
          accessibilityRole="button"
          accessibilityLabel={talkLabel}
          accessibilityHint="Records one question. Pause to send, or tap again to finish."
          accessibilityState={{ disabled: talkDisabled, busy: voice !== "idle" }}
          style={({ pressed }) => [
            styles.talk,
            voice === "listening" && styles.talkLive,
            talkDisabled && styles.talkDisabled,
            pressed && styles.talkPressed,
          ]}
        >
          <Text style={styles.talkText}>{talkLabel}</Text>
        </Pressable>
        <TextInput
          style={styles.input}
          value={url}
          onChangeText={setUrl}
          autoCapitalize="none"
          autoCorrect={false}
          placeholder="Luma server URL"
          placeholderTextColor="#777"
        />
        {transcript ? <Text style={styles.heard}>You said: {transcript}</Text> : null}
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
  cameraOff: {
    position: "absolute", top: 0, left: 0, right: 0, bottom: 0,
    alignItems: "center", justifyContent: "center", gap: 12, padding: 24,
  },
  cameraOffText: { color: "#9aa4b2", fontSize: 16, textAlign: "center" },
  overlay: { position: "absolute", top: 0, left: 0, right: 0, bottom: 0 },
  box: { position: "absolute", borderWidth: 2, borderColor: "#00e5ff" },
  label: {
    position: "absolute", top: -20, left: 0,
    backgroundColor: "#00e5ff", color: "#001018", fontSize: 12,
  },
  panel: { padding: 16, gap: 10, backgroundColor: "#111" },
  status: { color: "#00e5ff", fontSize: 13 },
  voiceStatus: { color: "#b8f5ff", fontSize: 14, minHeight: 18 },
  talk: {
    minHeight: 64,
    borderRadius: 12,
    backgroundColor: "#00e5ff",
    alignItems: "center",
    justifyContent: "center",
    paddingHorizontal: 16,
  },
  talkLive: { backgroundColor: "#ff4d6d" },
  talkDisabled: { backgroundColor: "#2a6f7a" },
  talkPressed: { opacity: 0.8 },
  talkText: { color: "#001018", fontSize: 22, fontWeight: "700" },
  input: {
    borderWidth: 1,
    borderColor: "#444",
    borderRadius: 8,
    padding: 10,
    color: "#fff",
  },
  heard: { color: "#9ad", fontSize: 15 },
  answer: { color: "#fff", fontSize: 18, minHeight: 60 },
  center: { flex: 1, alignItems: "center", justifyContent: "center", padding: 24, gap: 16 },
  text: { color: "#fff", fontSize: 18, textAlign: "center" },
});
