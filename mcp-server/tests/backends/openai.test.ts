import { describe, it, expect } from "vitest";
import { analyzeWithOpenAI, fixedChunks, OPENAI_MAX_CHUNK_SECONDS } from "../../src/backends/openai.js";
import { defaultConfig } from "../../src/config.js";
import { parseHMS } from "../../src/utils/timestamps.js";
import type { AudioResult, VideoMetadata } from "../../src/types.js";

// 16 kHz mono 16-bit WAV, as extractAudio produces.
const WAV_BYTES_PER_SECOND = 32_000;
const OPENAI_LIMIT_BYTES = 25 * 1024 * 1024;

function metadata(duration_seconds: number): VideoMetadata {
  return {
    duration: "", duration_seconds, resolution: "", width: 0, height: 0,
    codec: "", original_fps: 30, file_size: "", has_audio: true,
  };
}

function fakeDeps(duration: number, failChunk: number | null = null) {
  const extracted: Array<{ start: number; end: number }> = [];
  const calls: string[] = [];
  return {
    extracted,
    deps: {
      getMetadata: async () => metadata(duration),
      extract: async (_video: string, _dir: string, opts: { startTime?: string; endTime?: string; filename?: string } = {}) => {
        const start = opts.startTime ? parseHMS(opts.startTime) : 0;
        const end = opts.endTime ? parseHMS(opts.endTime) : duration;
        extracted.push({ start, end });
        return opts.filename ?? "audio.wav";
      },
      transcribe: async (wav: string): Promise<AudioResult> => {
        calls.push(wav);
        if (failChunk !== null && wav === `chunk-${failChunk}.wav`) throw new Error("413 too large");
        // One segment 5 s into each piece of audio.
        return { backend: "openai", transcription: [{ start: "00:00:05", end: "00:00:07", text: wav }], audio_tags: [], full_analysis: null };
      },
      silenceDetector: async () => [],
    },
  };
}

describe("fixedChunks", () => {
  it("splits a range into equal pieces no longer than the limit", () => {
    const chunks = fixedChunks(100, 1600, 600);
    expect(chunks).toHaveLength(3);
    expect(chunks[0].start).toBe(100);
    expect(chunks[2].end).toBe(1600);
    for (const c of chunks) expect(c.end - c.start).toBeLessThanOrEqual(600);
  });
});

describe("analyzeWithOpenAI", () => {
  it("sends short audio as a single file", async () => {
    const { deps, extracted } = fakeDeps(300);
    const result = await analyzeWithOpenAI("/v.mp4", defaultConfig, {}, deps);
    expect(extracted).toHaveLength(1);
    expect(result.transcription).toHaveLength(1);
  });

  it("splits a 2-hour video into pieces that each fit OpenAI's 25 MB limit", async () => {
    const { deps, extracted } = fakeDeps(7200);
    const result = await analyzeWithOpenAI("/v.mp4", defaultConfig, {}, deps);
    expect(extracted.length).toBeGreaterThan(1);
    for (const piece of extracted) {
      expect((piece.end - piece.start) * WAV_BYTES_PER_SECOND).toBeLessThan(OPENAI_LIMIT_BYTES);
    }
    // Pieces cover the whole video with no gaps.
    expect(extracted[0].start).toBe(0);
    expect(extracted[extracted.length - 1].end).toBe(7200);
    for (let i = 1; i < extracted.length; i++) expect(extracted[i].start).toBe(extracted[i - 1].end);
    // Each piece's timestamps are moved to its place in the video.
    expect(result.transcription.map((s) => parseHMS(s.start))).toEqual(extracted.map((p) => p.start + 5));
  });

  it("keeps timestamps relative to the slice start for a long slice", async () => {
    const { deps, extracted } = fakeDeps(7200);
    const result = await analyzeWithOpenAI("/v.mp4", defaultConfig, { startTime: "00:10:00", endTime: "00:40:00" }, deps);
    expect(extracted).toHaveLength(Math.ceil(1800 / OPENAI_MAX_CHUNK_SECONDS));
    expect(result.transcription.map((s) => s.start)).toEqual(["00:00:05", "00:10:05", "00:20:05"]);
  });

  it("marks a piece that fails twice and reports it in warnings", async () => {
    const { deps } = fakeDeps(1800, 1);
    const result = await analyzeWithOpenAI("/v.mp4", defaultConfig, { startTime: "00:00:00", endTime: "00:30:00" }, deps);
    expect(result.transcription.some((s) => s.text.includes("transcription failed"))).toBe(true);
    expect(result.warnings?.map((w) => w.event)).toEqual(["retry", "failed"]);
  });
});
