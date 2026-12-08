export const DEFAULT_URL =
  process.env.EXPO_PUBLIC_LUMA_URL ?? "http://192.168.1.10:8000";

export type DetectedObject = {
  id: string;
  label: string;
  confidence: number;
  box: { x: number; y: number; w: number; h: number };
  relation: string | null;
};

export type LookResult = {
  frame: {
    id: string;
    uri: string;
    captured_at: string;
    width: number | null;
    height: number | null;
    source: string;
    question: string | null;
  };
  frame_uri: string;
  analysis: {
    description: string;
    objects: Array<{ label: string; where: string | null; relation: string | null; confidence: number }>;
    visible_text: string[];
    memories: unknown[];
    uncertainty: string | null;
    evidence_ids: string[];
  };
  detections: DetectedObject[];
};

/** Legacy direct camera call. The app now keeps a live stream instead. */
export async function look(baseUrl: string, photoUri: string, question?: string): Promise<LookResult> {
  const body = new FormData();
  body.append("image", {
    uri: photoUri,
    name: "frame.jpg",
    type: "image/jpeg",
  } as unknown as Blob);
  if (question?.trim()) {
    body.append("question", question.trim());
  }

  const endpoint = `${baseUrl.replace(/\/+$/, "")}/vision/look`;
  const response = await fetch(endpoint, { method: "POST", body });
  if (!response.ok) {
    throw new Error(`Luma returned ${response.status}: ${await response.text()}`);
  }
  return (await response.json()) as LookResult;
}

export type TurnResult = {
  answer: string;
  detections: DetectedObject[];
  evidence_ids?: string[];
  actions?: string[];
};

function imagePart(photoUri: string): Blob {
  return {
    uri: photoUri,
    name: "frame.jpg",
    type: "image/jpeg",
  } as unknown as Blob;
}

/** Push one frame from the live camera. The backend keeps only the newest frame in memory. */
export async function sendFrame(baseUrl: string, sessionId: string, photoUri: string): Promise<void> {
  const body = new FormData();
  body.append("session_id", sessionId);
  body.append("image", imagePart(photoUri));

  const endpoint = `${baseUrl.replace(/\/+$/, "")}/agent/frame`;
  const response = await fetch(endpoint, { method: "POST", body });
  if (!response.ok) {
    throw new Error(`Luma returned ${response.status}: ${await response.text()}`);
  }
}

/** One conversational turn. No capture here: Luma uses the latest streamed frame. */
export async function turn(baseUrl: string, message: string, sessionId?: string): Promise<TurnResult> {
  const body = new FormData();
  body.append("message", message);
  if (sessionId) {
    body.append("session_id", sessionId);
  }

  const endpoint = `${baseUrl.replace(/\/+$/, "")}/agent/turn`;
  const response = await fetch(endpoint, { method: "POST", body });
  if (!response.ok) {
    throw new Error(`Luma returned ${response.status}: ${await response.text()}`);
  }
  return (await response.json()) as TurnResult;
}

/** Old name kept for callers that still import it. */
export const ask = turn;

export type VoiceTurnResult = TurnResult & {
  transcript: string;
  /** True for silence or Luma's own echo: listen again instead of answering. */
  silent?: boolean;
};

function audioName(uri: string): string {
  const name = uri.split("/").pop() || "clip.m4a";
  return name.includes(".") ? name : `${name}.m4a`;
}

function audioType(uri: string): string {
  const extension = audioName(uri).split(".").pop()?.toLowerCase();
  switch (extension) {
    case "mp3": return "audio/mpeg";
    case "wav": return "audio/wav";
    case "webm": return "audio/webm";
    default: return "audio/mp4";
  }
}

/** One spoken turn: upload a short clip; the omni model hears it and answers. */
export async function voiceTurn(
  baseUrl: string,
  audioUri: string,
  sessionId?: string,
): Promise<VoiceTurnResult> {
  const body = new FormData();
  body.append("audio", {
    uri: audioUri,
    name: audioName(audioUri),
    type: audioType(audioUri),
  } as unknown as Blob);
  if (sessionId) {
    body.append("session_id", sessionId);
  }

  const endpoint = `${baseUrl.replace(/\/+$/, "")}/agent/voice`;
  const response = await fetch(endpoint, { method: "POST", body });
  if (!response.ok) {
    let detail = `Luma returned ${response.status}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload?.detail) detail = payload.detail;
    } catch {
      // keep the status when the body is not JSON
    }
    throw new Error(detail);
  }
  return (await response.json()) as VoiceTurnResult;
}
