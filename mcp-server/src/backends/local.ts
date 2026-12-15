import { execFile } from "child_process";
import { promisify } from "util";
import {
  existsSync,
  mkdirSync,
  rmSync,
  createReadStream,
  readFileSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from "fs";
import { createHash } from "crypto";
import { basename, dirname, join } from "path";
import { pipeline } from "stream/promises";
import { detectPlatform, recommendWhisperModel } from "../utils/platform.js";
import { formatHMS } from "../utils/timestamps.js";
import type { AudioResult, TranscriptionSegment, AudioTag } from "../types.js";
import type { WhisperEngine, WhisperModel } from "../types.js";

const execFileAsync = promisify(execFile);

function resolveModel(model: WhisperModel): string {
  if (model === "auto") {
    return recommendWhisperModel(detectPlatform().ram_gb);
  }
  return model;
}

export interface WhisperOptions {
  engine: WhisperEngine;
  model: WhisperModel;
  whisperAt: boolean;
  modelDir: string;
}

export async function transcribeWithWhisper(
  wavPath: string,
  options: WhisperOptions,
): Promise<AudioResult> {
  const { engine, model, whisperAt, modelDir } = options;

  if (engine === "cpp") {
    return transcribeWithWhisperCpp(wavPath, model, modelDir);
  }
  return transcribeWithWhisperPython(wavPath, model, whisperAt);
}

async function transcribeWithWhisperCpp(
  wavPath: string,
  model: string,
  modelDir: string,
): Promise<AudioResult> {
  const resolved = resolveModel(model as WhisperModel);
  const modelPath = `${modelDir}/ggml-${resolved}.bin`;

  // SHA-256 checksums verified against HuggingFace Git LFS pointers
  const KNOWN_CHECKSUMS: Record<string, string> = {
    "tiny":            "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21",
    "tiny.en":         "921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f",
    "base":            "60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe",
    "base.en":         "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002",
    "small":           "1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b",
    "small.en":        "c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d",
    "medium":          "6c14d5adee5f86394037b4e4e8b59f1673b6cee10e3cf0b11bbdbee79c156208",
    "medium.en":       "cc37e93478338ec7700281a7ac30a10128929eb8f427dda2e865faa8f6da4356",
    "large-v1":        "7d99f41a10525d0206bddadd86760181fa920438b6b33237e3118ff6c83bb53d",
    "large-v2":        "9a423fe4d40c82774b6af34115b8b935f34152246eb19e80e376071d3f999487",
    "large-v3":        "64d182b440b98d5203c4f9bd541544d84c605196c4f7b845dfa11fb23594d1e2",
    "large-v3-turbo":  "1fc70f774d38eb169993ac391eea357ef47c88757ef72ee5943879b7e8e2bc69",
  };

  await ensureModelFile(
    modelPath,
    `https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-${resolved}.bin`,
    KNOWN_CHECKSUMS[resolved],
    `whisper model ggml-${resolved}.bin`,
  );

  // Silero VAD model — small (~2MB), downloaded once and reused. Without VAD,
  // whisper-cli hallucinates fabricated text on silent / score-only audio.
  // See https://github.com/openai/whisper/discussions/679 for the failure mode.
  const vadModelPath = `${modelDir}/ggml-silero-v5.1.2.bin`;
  await ensureModelFile(
    vadModelPath,
    "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin",
    undefined,
    "Silero VAD model",
  );

  // --output-json writes a JSON *file*, not stdout. We give it an explicit
  // prefix via -of so we know where to read from, then read, parse, clean up.
  const outputPrefix = join(dirname(wavPath), basename(wavPath, ".wav"));

  await execFileAsync(
    "whisper-cli",
    [
      "--model", modelPath,
      "--file", wavPath,
      "--output-json",
      "--output-file", outputPrefix,
      "--language", "auto",
      "--vad",
      "--vad-model", vadModelPath,
    ],
    { timeout: 600_000, maxBuffer: 50 * 1024 * 1024 },
  );

  const jsonPath = `${outputPrefix}.json`;
  if (!existsSync(jsonPath)) {
    throw new Error(
      `whisper-cli did not produce expected JSON output at ${jsonPath}`,
    );
  }
  const rawJson = readFileSync(jsonPath, "utf-8");
  try { unlinkSync(jsonPath); } catch { /* best-effort cleanup */ }

  return parseWhisperOutput(normalizeWhisperCppJson(rawJson));
}

const MODEL_DOWNLOAD_TIMEOUT_MS = 60 * 60 * 1000;

async function sha256File(path: string): Promise<string> {
  const hash = createHash("sha256");
  await pipeline(createReadStream(path), hash);
  return hash.digest("hex");
}

export interface DownloadDeps {
  download?: (url: string, partPath: string) => Promise<void>;
}

async function curlDownload(url: string, partPath: string): Promise<void> {
  // --fail: an HTTP error must fail the command instead of saving the error
  // page as the model. -C -: resume a partial download left by a timeout.
  await execFileAsync(
    "curl",
    ["--fail", "--location", "--silent", "--show-error", "--retry", "3", "-C", "-", "-o", partPath, url],
    { timeout: MODEL_DOWNLOAD_TIMEOUT_MS },
  );
}

/**
 * Makes sure a model file exists and is intact before it is used.
 *
 * Downloads go to `<path>.part` and are moved into place only once complete
 * and, when a checksum is known, verified, so a failed or interrupted
 * download can never be mistaken for a usable model. A model file left by an
 * earlier version is checked once against its known checksum (recorded with
 * a `<path>.verified` marker) and downloaded again if it does not match.
 */
export async function ensureModelFile(
  path: string,
  url: string,
  expectedSha: string | undefined,
  label: string,
  deps: DownloadDeps = {},
): Promise<void> {
  const download = deps.download ?? curlDownload;
  const markerPath = `${path}.verified`;
  const partPath = `${path}.part`;

  if (existsSync(path)) {
    if (!expectedSha || existsSync(markerPath)) return;
    if ((await sha256File(path)) === expectedSha) {
      writeFileSync(markerPath, expectedSha);
      return;
    }
    console.error(`[cvv] ${label} on disk does not match its checksum; downloading it again`);
    rmSync(path, { force: true });
  }

  mkdirSync(dirname(path), { recursive: true });
  console.error(`[cvv] Downloading ${label}...`);
  try {
    await download(url, partPath);
  } catch (err) {
    // The partial file is kept so the next attempt can resume it.
    const detail = err instanceof Error ? err.message : String(err);
    throw new Error(`Failed to download ${label} from ${url}: ${detail}`);
  }

  if (!existsSync(partPath)) {
    throw new Error(`Failed to download ${label} from ${url}: no file was written`);
  }

  if (expectedSha) {
    const actual = await sha256File(partPath);
    if (actual !== expectedSha) {
      rmSync(partPath, { force: true });
      throw new Error(
        `Checksum mismatch for ${label}: expected ${expectedSha}, got ${actual}. ` +
          "The download was corrupt or tampered with and has been deleted; try again.",
      );
    }
  } else {
    console.error(`[cvv] Warning: no known checksum for ${label}; skipping verification`);
  }

  renameSync(partPath, path);
  if (expectedSha) writeFileSync(markerPath, expectedSha);
  console.error(`[cvv] ${label} ready at ${path}`);
}

// whisper-cli writes segments as { timestamps: { from, to }, offsets: { from, to }, text }
// where offsets are in milliseconds. parseWhisperOutput expects seg.start / seg.end
// in seconds. Normalize so parseWhisperOutput's existing logic works.
function normalizeWhisperCppJson(raw: string): string {
  try {
    const parsed = JSON.parse(raw);
    const segments = Array.isArray(parsed.transcription) ? parsed.transcription : [];
    for (const seg of segments) {
      if (seg && typeof seg === "object" && seg.offsets) {
        if (typeof seg.start === "undefined" && typeof seg.offsets.from === "number") {
          seg.start = seg.offsets.from / 1000;
        }
        if (typeof seg.end === "undefined" && typeof seg.offsets.to === "number") {
          seg.end = seg.offsets.to / 1000;
        }
      }
    }
    return JSON.stringify(parsed);
  } catch {
    return raw;
  }
}

async function transcribeWithWhisperPython(
  wavPath: string,
  model: WhisperModel,
  whisperAt: boolean,
): Promise<AudioResult> {
  const command = whisperAt ? "whisper-at" : "whisper";

  // The Python CLI only accepts real model names, so resolve "auto" here
  // (every name recommendWhisperModel returns is one it knows).
  const resolvedModel = resolveModel(model);

  // openai-whisper Python CLI does not accept "auto" for --language;
  // omitting the flag triggers the built-in language auto-detection from
  // the first 30 seconds of audio, which is the behavior we want.
  //
  // The CLI prints "[00:00.000 --> 00:05.000] text" lines on stdout, not
  // JSON; the JSON goes to <output_dir>/<input name>.json. Pin output_dir to
  // the wav's scratch directory, read that file, then delete it.
  const outputDir = dirname(wavPath);
  const jsonPath = join(outputDir, basename(wavPath, ".wav") + ".json");

  await execFileAsync(command, [
    wavPath,
    "--model", resolvedModel,
    "--output_format", "json",
    "--output_dir", outputDir,
    "--verbose", "False",
  ], { timeout: 600_000, maxBuffer: 50 * 1024 * 1024 });

  if (!existsSync(jsonPath)) {
    throw new Error(`${command} did not produce expected JSON output at ${jsonPath}`);
  }
  const rawJson = readFileSync(jsonPath, "utf-8");
  try { rmSync(jsonPath, { force: true }); } catch { /* best-effort cleanup */ }

  return parseWhisperOutput(rawJson);
}

function parseWhisperOutput(output: string): AudioResult {
  const transcription: TranscriptionSegment[] = [];
  const audioTags: AudioTag[] = [];

  try {
    const parsed = JSON.parse(output);
    const segments = parsed.segments || parsed.transcription || [];

    for (const seg of segments) {
      transcription.push({
        start: formatHMS(seg.start ?? seg.from ?? 0),
        end: formatHMS(seg.end ?? seg.to ?? 0),
        text: (seg.text || "").trim(),
      });
    }

    if (parsed.audio_tags || parsed.labels) {
      const tags = parsed.audio_tags || parsed.labels || [];
      for (const tag of tags) {
        audioTags.push({
          start: formatHMS(tag.start ?? 0),
          end: formatHMS(tag.end ?? 0),
          tag: tag.tag || tag.label || tag.name || "unknown",
        });
      }
    }
  } catch {
    if (output.trim()) {
      transcription.push({ start: "00:00:00", end: "00:00:00", text: output.trim() });
    }
  }

  return {
    backend: "local",
    transcription,
    audio_tags: audioTags,
    full_analysis: null,
  };
}
