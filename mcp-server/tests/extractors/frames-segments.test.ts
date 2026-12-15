import { describe, it, expect, afterEach } from "vitest";
import { extractFramesBySegments, fitSegmentsToFrameBudget, generateTimestampsForSegment } from "../../src/extractors/frames.js";
import { join } from "path";
import { rmSync, existsSync, mkdirSync, writeFileSync, readFileSync } from "fs";
import { tmpdir } from "os";
import type { Segment } from "../../src/types.js";

const FIXTURE = join(import.meta.dirname, "../fixtures/test-3s.mp4");
const OUT_DIR = join(tmpdir(), "cvv-segments-test-" + Date.now());

describe("segment-based frame extraction", () => {
  afterEach(() => {
    if (existsSync(OUT_DIR)) rmSync(OUT_DIR, { recursive: true, force: true });
  });

  describe("generateTimestampsForSegment", () => {
    it("generates timestamps at the given fps within the range", () => {
      const timestamps = generateTimestampsForSegment(
        { start: "00:00:00", end: "00:00:04", fps: 1 },
      );
      expect(timestamps).toEqual(["00:00:00", "00:00:01", "00:00:02", "00:00:03"]);
    });

    it("handles fractional fps", () => {
      const timestamps = generateTimestampsForSegment(
        { start: "00:00:00", end: "00:00:10", fps: 0.5 },
      );
      expect(timestamps).toEqual(["00:00:00", "00:00:02", "00:00:04", "00:00:06", "00:00:08"]);
    });
  });

  describe("extractFramesBySegments", () => {
    it("extracts frames for a single segment", async () => {
      const segments: Segment[] = [
        { start: "00:00:00", end: "00:00:03", fps: 1, resolution: 256 },
      ];
      const result = await extractFramesBySegments(FIXTURE, segments, OUT_DIR, "png");
      expect(result.length).toBeGreaterThanOrEqual(2);
      expect(result[0].timestamp).toBeDefined();
      expect(result[0].image).toBeDefined();
      expect(result[0].format).toBe("png");
      expect(result[0].resolution).toBe(256);
    });

    it("returns exactly the frames of each segment when segments share a resolution", async () => {
      // Segment A yields 2 frames, segment B yields 1. With a shared output
      // dir, B's ffmpeg run overwrites frame_0001 and its directory scan also
      // picks up A's leftover frame_0002, returning frames B never extracted.
      const segments: Segment[] = [
        { start: "00:00:00", end: "00:00:02", fps: 1, resolution: 256 },
        { start: "00:00:02", end: "00:00:03", fps: 1, resolution: 256 },
      ];
      const result = await extractFramesBySegments(FIXTURE, segments, OUT_DIR, "png");

      expect(result.map((f) => f.timestamp)).toEqual(["00:00:00", "00:00:01", "00:00:02"]);
      const paths = result.map((f) => f.sourcePath);
      expect(new Set(paths).size).toBe(paths.length);
      for (const p of paths) expect(existsSync(p!)).toBe(true);
    });

    it("ignores frame files already present in the output directory", async () => {
      const staleDir = join(OUT_DIR, "256");
      mkdirSync(staleDir, { recursive: true });
      for (let i = 1; i <= 5; i++) {
        writeFileSync(join(staleDir, `frame_000${i}.png`), "stale");
      }

      const segments: Segment[] = [
        { start: "00:00:01", end: "00:00:02", fps: 1, resolution: 256 },
      ];
      const result = await extractFramesBySegments(FIXTURE, segments, OUT_DIR, "png");

      expect(result.map((f) => f.timestamp)).toEqual(["00:00:01"]);
      expect(readFileSync(result[0].sourcePath!).toString()).not.toBe("stale");
    });
  });
});

describe("sub-second frame timestamps", () => {
  it("labels every sample distinctly above 1 fps", () => {
    const timestamps = generateTimestampsForSegment({ start: "00:00:00", end: "00:00:02", fps: 2 });
    expect(timestamps).toEqual(["00:00:00", "00:00:00.500", "00:00:01", "00:00:01.500"]);
  });

  it("extracts distinctly labelled frames when a segment runs faster than 1 fps", async () => {
    const out = join(tmpdir(), "cvv-subsecond-" + Date.now());
    try {
      const frames = await extractFramesBySegments(
        FIXTURE,
        [{ start: "00:00:00", end: "00:00:02", fps: 4, resolution: 128 }],
        out,
        "jpeg",
      );
      expect(frames.length).toBeGreaterThanOrEqual(7);
      expect(new Set(frames.map((f) => f.timestamp)).size).toBe(frames.length);
      expect(frames[1].timestamp).toBe("00:00:00.250");
    } finally {
      rmSync(out, { recursive: true, force: true });
    }
  });

  it("accepts a sub-second segment start", async () => {
    const out = join(tmpdir(), "cvv-subsecond-start-" + Date.now());
    try {
      const frames = await extractFramesBySegments(
        FIXTURE,
        [{ start: "00:00:00.500", end: "00:00:01.500", fps: 2, resolution: 128 }],
        out,
        "jpeg",
      );
      expect(frames.map((f) => f.timestamp)).toEqual(["00:00:00.500", "00:00:01"]);
    } finally {
      rmSync(out, { recursive: true, force: true });
    }
  });
});

describe("fitSegmentsToFrameBudget", () => {
  it("leaves segments alone when they fit", () => {
    const segments: Segment[] = [{ start: "00:00:00", end: "00:00:10", fps: 1 }];
    const result = fitSegmentsToFrameBudget(segments, 100);
    expect(result.scaled).toBe(false);
    expect(result.segments).toBe(segments);
  });

  it("lowers every segment's fps by the same factor and caps the total", () => {
    const segments: Segment[] = [
      { start: "00:00:00", end: "00:10:00", fps: 2 }, // 1200 frames
      { start: "00:20:00", end: "00:30:00", fps: 1 }, // 600 frames
    ];
    const result = fitSegmentsToFrameBudget(segments, 90);
    expect(result.scaled).toBe(true);
    expect(result.requestedFrames).toBe(1800);
    expect(result.segments[0].fps).toBeCloseTo(0.1);
    expect(result.segments[1].fps).toBeCloseTo(0.05);
    const total = result.segments.reduce((sum, s) => sum + (s.max_frames ?? 0), 0);
    expect(total).toBeLessThanOrEqual(90);
    // Both ranges keep frames: the later one is not starved.
    expect(result.segments[1].max_frames).toBeGreaterThan(0);
  });

  it("holds real extraction to the budget", async () => {
    const out = join(tmpdir(), "cvv-budget-" + Date.now());
    try {
      const { segments } = fitSegmentsToFrameBudget(
        [
          { start: "00:00:00", end: "00:00:01", fps: 30, resolution: 128 },
          { start: "00:00:01", end: "00:00:03", fps: 30, resolution: 128 },
        ],
        6,
      );
      const frames = await extractFramesBySegments(FIXTURE, segments, out, "jpeg");
      expect(frames.length).toBeLessThanOrEqual(6);
      expect(frames.some((f) => f.timestamp >= "00:00:01")).toBe(true);
    } finally {
      rmSync(out, { recursive: true, force: true });
    }
  });
});
