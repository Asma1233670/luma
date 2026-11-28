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
