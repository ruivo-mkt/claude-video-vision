import type { AudioResult, AudioTag, TranscriptionSegment } from "../types.js";

export function parseHMS(timestamp: string): number {
  const parts = timestamp.split(":").map(Number);
  if (parts.length !== 3 || parts.some((n) => Number.isNaN(n))) {
    throw new Error(`Invalid HH:MM:SS timestamp: ${timestamp}`);
  }
  const [h, m, s] = parts;
  return h * 3600 + m * 60 + s;
}

export function formatHMS(seconds: number): string {
  const clamped = Math.max(0, seconds);
  const h = Math.floor(clamped / 3600);
  const m = Math.floor((clamped % 3600) / 60);
  const s = Math.floor(clamped % 60);
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

/**
 * Accepted format for timestamps passed in to tools: HH:MM:SS, optionally
 * with up to three decimal places (HH:MM:SS.mmm) to address a moment inside
 * a second.
 */
export const HMS_INPUT_REGEX = /^\d{2}:\d{2}:\d{2}(\.\d{1,3})?$/;
export const HMS_INPUT_MESSAGE = "Must be HH:MM:SS or HH:MM:SS.mmm format";

/**
 * Formats a frame's position with millisecond precision when it falls inside
 * a second: "00:00:01" for whole seconds, "00:00:01.500" otherwise. Frames
 * sampled faster than 1 fps would otherwise share a label (and, in the
 * session cache, a file name).
 */
export function formatPreciseHMS(seconds: number): string {
  const totalMs = Math.max(0, Math.round(seconds * 1000));
  const whole = formatHMS(Math.floor(totalMs / 1000));
  const ms = totalMs % 1000;
  return ms === 0 ? whole : `${whole}.${String(ms).padStart(3, "0")}`;
}

/**
 * Lenient parser for timestamps produced by a model or external tool:
 * accepts "HH:MM:SS", "MM:SS" or "SS", each with optional decimals.
 * Returns null instead of throwing when the value cannot be read.
 */
export function parseLooseTimestamp(value: unknown): number | null {
  if (typeof value === "number") return Number.isFinite(value) && value >= 0 ? value : null;
  if (typeof value !== "string") return null;
  const parts = value.trim().replace(",", ".").split(":");
  if (parts.length === 0 || parts.length > 3) return null;
  if (parts.some((p) => !/^\d+(\.\d+)?$/.test(p))) return null;
  return parts.map(Number).reduce((total, part) => total * 60 + part, 0);
}

export function shiftAudioResult(
  result: AudioResult,
  offsetSeconds: number,
): AudioResult {
  if (offsetSeconds === 0) {
    return result;
  }

  const shiftSegment = <T extends TranscriptionSegment | AudioTag>(entry: T): T => ({
    ...entry,
    start: formatHMS(parseHMS(entry.start) + offsetSeconds),
    end: formatHMS(parseHMS(entry.end) + offsetSeconds),
  });

  return {
    ...result,
    transcription: result.transcription.map(shiftSegment),
    audio_tags: result.audio_tags.map(shiftSegment),
  };
}
