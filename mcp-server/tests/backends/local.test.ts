import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { createHash } from "crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "fs";
import { basename, join } from "path";
import { tmpdir } from "os";

// Capture invocations of execFile so we can inspect the args the python
// branch passes to the openai-whisper CLI. The fake behaves like the real
// CLI: it prints progress lines on stdout and writes the JSON transcript to
// <output_dir>/<input name>.json.
const execFileCalls: Array<{ command: string; args: string[] }> = [];

const WHISPER_JSON = JSON.stringify({
  text: " Hello there. General Kenobi.",
  segments: [
    { id: 0, start: 0.0, end: 2.5, text: " Hello there." },
    { id: 1, start: 62.0, end: 64.8, text: " General Kenobi." },
  ],
  language: "en",
});

vi.mock("child_process", () => ({
  execFile: (
    command: string,
    args: string[],
    _options: unknown,
    callback: (
      err: Error | null,
      result: { stdout: string; stderr: string },
    ) => void,
  ) => {
    execFileCalls.push({ command, args });
    const outputDir = args[args.indexOf("--output_dir") + 1];
    const jsonName = basename(args[0], ".wav") + ".json";
    writeFileSync(join(outputDir, jsonName), WHISPER_JSON);
    callback(null, {
      stdout: "[00:00.000 --> 00:02.500]  Hello there.\n[01:02.000 --> 01:04.800]  General Kenobi.\n",
      stderr: "",
    });
  },
}));

import { ensureModelFile, transcribeWithWhisper } from "../../src/backends/local.js";

describe("transcribeWithWhisperPython", () => {
  let dir: string;
  let wavPath: string;

  beforeEach(() => {
    execFileCalls.length = 0;
    dir = mkdtempSync(join(tmpdir(), "cvv-whisper-py-"));
    wavPath = join(dir, "temp_abc123.wav");
  });

  afterEach(() => {
    rmSync(dir, { recursive: true, force: true });
  });

  const run = (model: "small" | "auto" = "small", whisperAt = false) =>
    transcribeWithWhisper(wavPath, { engine: "python", model, whisperAt, modelDir: "" });

  it("does NOT pass --language (openai-whisper rejects 'auto')", async () => {
    await run();
    expect(execFileCalls).toHaveLength(1);
    const { command, args } = execFileCalls[0];
    expect(command).toBe("whisper");
    expect(args).not.toContain("--language");
  });

  it("resolves model 'auto' to a real model name before calling the CLI", async () => {
    await run("auto");
    const { args } = execFileCalls[0];
    const model = args[args.indexOf("--model") + 1];
    expect(model).not.toBe("auto");
    expect(["tiny", "small", "large-v3-turbo", "large-v3"]).toContain(model);
  });

  it("passes --output_dir set to dirname(wavPath)", async () => {
    await run();
    const { args } = execFileCalls[0];
    expect(args[args.indexOf("--output_dir") + 1]).toBe(dir);
  });

  it("uses 'whisper-at' command when whisperAt option is true", async () => {
    await run("small", true);
    expect(execFileCalls[0].command).toBe("whisper-at");
  });

  it("reads segments with timestamps from the JSON file, not stdout", async () => {
    const result = await run();
    expect(result.transcription).toEqual([
      { start: "00:00:00", end: "00:00:02", text: "Hello there." },
      { start: "00:01:02", end: "00:01:04", text: "General Kenobi." },
    ]);
  });

  it("deletes the JSON file derived from the wav name after reading it", async () => {
    await run();
    expect(existsSync(join(dir, "temp_abc123.json"))).toBe(false);
  });
});

describe("ensureModelFile", () => {
  let dir: string;
  const goodBytes = "real model bytes";
  const goodSha = createHash("sha256").update(goodBytes).digest("hex");

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), "cvv-model-"));
  });

  afterEach(() => {
    rmSync(dir, { recursive: true, force: true });
  });

  it("moves a verified download into place and records it", async () => {
    const path = join(dir, "ggml-tiny.bin");
    await ensureModelFile(path, "https://example/model", goodSha, "test model", {
      download: async (_url, part) => writeFileSync(part, goodBytes),
    });
    expect(readFileSync(path, "utf-8")).toBe(goodBytes);
    expect(existsSync(`${path}.part`)).toBe(false);
    expect(existsSync(`${path}.verified`)).toBe(true);
  });

  it("deletes a download whose checksum does not match, so the next run retries", async () => {
    const path = join(dir, "ggml-tiny.bin");
    await expect(
      ensureModelFile(path, "https://example/model", goodSha, "test model", {
        download: async (_url, part) => writeFileSync(part, "<html>error page</html>"),
      }),
    ).rejects.toThrow(/Checksum mismatch/);
    expect(existsSync(path)).toBe(false);
    expect(existsSync(`${path}.part`)).toBe(false);
  });

  it("never leaves a usable-looking model behind when the download fails", async () => {
    const path = join(dir, "ggml-tiny.bin");
    await expect(
      ensureModelFile(path, "https://example/model", goodSha, "test model", {
        download: async (_url, part) => {
          writeFileSync(part, "half a fi");
          throw new Error("timed out");
        },
      }),
    ).rejects.toThrow(/Failed to download test model/);
    expect(existsSync(path)).toBe(false);
    // The partial file is kept for the next attempt to resume.
    expect(existsSync(`${path}.part`)).toBe(true);
  });

  it("replaces a corrupt model left on disk by an earlier version", async () => {
    const path = join(dir, "ggml-tiny.bin");
    writeFileSync(path, "<html>error page</html>");
    let downloads = 0;
    await ensureModelFile(path, "https://example/model", goodSha, "test model", {
      download: async (_url, part) => {
        downloads++;
        writeFileSync(part, goodBytes);
      },
    });
    expect(downloads).toBe(1);
    expect(readFileSync(path, "utf-8")).toBe(goodBytes);
  });

  it("checks an existing good model once, then trusts the marker", async () => {
    const path = join(dir, "ggml-tiny.bin");
    writeFileSync(path, goodBytes);
    const download = vi.fn();
    await ensureModelFile(path, "https://example/model", goodSha, "test model", { download });
    expect(existsSync(`${path}.verified`)).toBe(true);
    await ensureModelFile(path, "https://example/model", goodSha, "test model", { download });
    expect(download).not.toHaveBeenCalled();
  });
});
