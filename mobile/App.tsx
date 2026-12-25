import { useEffect, useRef, useState } from "react";
import {
  AccessibilityInfo,
  AppState,
  Button,
  Image,
  LayoutChangeEvent,
  Pressable,
  StyleSheet,
  Switch,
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
const LUMA_LOGO = require("./assets/luma-logo.png");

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
  const [warmVoice, setWarmVoice] = useState(false);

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
    // Fast device speech starts immediately. The warm server voice is opt-in:
    // synthesizing a whole answer first adds a noticeable pause.
    if (!warmVoice) {
      speakSystem(text, onDone);
      return;
    }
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

  if (!permission) {
    return (
      <View style={styles.center}>
        <Image source={LUMA_LOGO} style={styles.centerLogo} resizeMode="contain" accessibilityLabel="Luma" />
        <Text style={styles.text}>Starting Luma…</Text>
      </View>
    );
  }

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
      <View style={styles.header}>
        <Image
          source={LUMA_LOGO}
          style={styles.logo}
          resizeMode="contain"
          accessibilityRole="image"
          accessibilityLabel="Luma"
        />
        <View style={styles.statusPill}>
          <View style={[styles.statusDot, cameraGranted && streaming ? styles.statusDotLive : null]} />
          <Text style={styles.statusText}>
            {!cameraGranted ? "Camera off" : streaming ? "Live" : "Connecting"}
          </Text>
        </View>
      </View>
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
            <Image
              source={LUMA_LOGO}
              style={styles.cameraOffLogo}
              resizeMode="contain"
              accessibilityRole="image"
              accessibilityLabel="Luma"
            />
            <Text style={styles.cameraOffText}>Camera is off. Voice still works.</Text>
            <Button title="Enable camera" onPress={requestPermission} color="#FFB45C" />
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
        {transcript ? (
          <View style={styles.heardCard}>
            <Text style={styles.heardLabel}>You said</Text>
            <Text style={styles.heard}>{transcript}</Text>
          </View>
        ) : null}
        {answer ? (
          <View style={styles.answerCard}>
            <Text style={styles.answer} accessibilityLiveRegion="polite">
              {answer}
            </Text>
          </View>
        ) : null}
        <View style={styles.voiceRow}>
          <View style={styles.voiceText}>
            <Text style={styles.voiceLabel}>Warm voice</Text>
            <Text style={styles.voiceHint}>Richer, but adds a short delay</Text>
          </View>
          <Switch
            value={warmVoice}
            onValueChange={setWarmVoice}
            accessibilityLabel="Warm voice"
            accessibilityHint="Richer voice, but it takes longer to start."
            trackColor={{ false: "#262C36", true: "#FFB45C" }}
            thumbColor={warmVoice ? "#24140A" : "#9AA4B2"}
          />
        </View>
        <TextInput
          style={styles.input}
          value={url}
          onChangeText={setUrl}
          autoCapitalize="none"
          autoCorrect={false}
          placeholder="Luma server URL"
          placeholderTextColor="#6B7480"
        />
      </View>
    </View>
  );
}

const colors = {
  bg: "#0B0D10",
  surface: "#14181F",
  text: "#F7F3EA",
  muted: "#9AA4B2",
  amber: "#FFB45C",
  coral: "#FF6B6B",
  line: "#262C36",
};

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: colors.bg },
  header: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    paddingHorizontal: 14,
    paddingVertical: 10,
    backgroundColor: colors.bg,
    borderBottomWidth: 1,
    borderBottomColor: colors.line,
  },
  logo: { width: 128, height: 44 },
  statusPill: {
    flexDirection: "row",
    alignItems: "center",
    gap: 6,
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 999,
    backgroundColor: colors.surface,
    borderWidth: 1,
    borderColor: colors.line,
  },
  statusDot: { width: 8, height: 8, borderRadius: 4, backgroundColor: colors.muted },
  statusDotLive: {
    backgroundColor: colors.amber,
    shadowColor: colors.amber,
    shadowOpacity: 0.6,
    shadowRadius: 6,
    shadowOffset: { width: 0, height: 0 },
    elevation: 4,
  },
  statusText: { color: colors.muted, fontSize: 12, fontWeight: "600", letterSpacing: 0.3 },
  cameraWrap: { flex: 1, position: "relative", backgroundColor: "#05070A" },
  camera: { position: "absolute", top: 0, left: 0, right: 0, bottom: 0 },
  cameraOff: {
    position: "absolute", top: 0, left: 0, right: 0, bottom: 0,
    alignItems: "center", justifyContent: "center", gap: 14, padding: 24,
    backgroundColor: colors.bg,
  },
  cameraOffLogo: { width: 200, height: 68, marginBottom: 4 },
  cameraOffText: {
    color: colors.muted, fontSize: 17, lineHeight: 24, textAlign: "center", maxWidth: 280,
  },
  overlay: { position: "absolute", top: 0, left: 0, right: 0, bottom: 0 },
  box: {
    position: "absolute", borderWidth: 2, borderColor: colors.amber, borderRadius: 4,
    backgroundColor: "rgba(255, 180, 92, 0.08)",
  },
  label: {
    position: "absolute", top: -22, left: 0,
    backgroundColor: colors.amber, color: "#24140A", fontSize: 11,
    fontWeight: "700", paddingHorizontal: 5, paddingVertical: 2, borderRadius: 4,
  },
  panel: {
    padding: 16, gap: 12, backgroundColor: colors.bg,
    borderTopWidth: 1, borderTopColor: colors.line,
  },
  voiceStatus: {
    color: colors.muted, fontSize: 14, lineHeight: 20, minHeight: 20, textAlign: "center",
  },
  talk: {
    minHeight: 72,
    borderRadius: 999,
    backgroundColor: colors.amber,
    alignItems: "center",
    justifyContent: "center",
    paddingHorizontal: 20,
    shadowColor: colors.amber,
    shadowOpacity: 0.25,
    shadowRadius: 18,
    shadowOffset: { width: 0, height: 8 },
    elevation: 8,
  },
  talkLive: {
    backgroundColor: colors.coral,
    shadowColor: colors.coral,
    shadowOpacity: 0.3,
  },
  talkDisabled: { backgroundColor: "#2A3038", shadowOpacity: 0, elevation: 0 },
  talkPressed: { opacity: 0.9 },
  talkText: { color: "#24140A", fontSize: 21, fontWeight: "800", letterSpacing: 0.2 },
  heardCard: {
    backgroundColor: colors.surface,
    borderRadius: 14,
    padding: 12,
    gap: 2,
    borderLeftWidth: 3,
    borderLeftColor: colors.amber,
  },
  heardLabel: {
    color: colors.muted, fontSize: 11, fontWeight: "700",
    letterSpacing: 0.8, textTransform: "uppercase",
  },
  heard: { color: colors.text, fontSize: 16, lineHeight: 22 },
  answerCard: {
    backgroundColor: colors.surface,
    borderRadius: 18,
    padding: 14,
    borderWidth: 1,
    borderColor: colors.line,
  },
  answer: { color: colors.text, fontSize: 20, lineHeight: 28 },
  voiceRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    gap: 12,
    paddingHorizontal: 2,
  },
  voiceText: { flex: 1 },
  voiceLabel: { color: colors.text, fontSize: 15, fontWeight: "600" },
  voiceHint: { color: colors.muted, fontSize: 12 },
  input: {
    borderWidth: 1,
    borderColor: colors.line,
    borderRadius: 12,
    padding: 12,
    color: colors.text,
    backgroundColor: colors.surface,
    fontSize: 14,
    minHeight: 44,
  },
  center: {
    flex: 1, alignItems: "center", justifyContent: "center",
    padding: 24, gap: 16, backgroundColor: colors.bg,
  },
  centerLogo: { width: 180, height: 62 },
  text: { color: colors.text, fontSize: 18, textAlign: "center" },
});
