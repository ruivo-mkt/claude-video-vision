import { mkdtempSync, readFileSync, rmSync } from "fs";
import { tmpdir } from "os";
import { join } from "path";
import type { AudioResult, ChunkPlan, ChunkWarning, Config, TranscriptionSegment } from "../types.js";
import { formatHMS, parseHMS } from "../utils/timestamps.js";
import { extractAudio } from "../extractors/audio.js";
import { getVideoMetadata } from "../extractors/frames.js";
import { planChunks, type SilenceDetector } from "../extractors/audio-chunker.js";

/**
 * OpenAI's transcription endpoint rejects uploads over 25 MB. The extracted
 * audio is 16 kHz mono 16-bit WAV, 32,000 bytes per second, so one file holds
 * at most ~13.6 minutes. Audio longer than OPENAI_MAX_CHUNK_SECONDS is split.
 */
export const OPENAI_MAX_CHUNK_SECONDS = 600; // 19.2 MB of WAV

/**
 * Target size handed to the silence-aware planner. Its chunks can grow to
 * just under twice this (the tail merges into the last chunk) plus 30 s of
 * silence search, which 300 s keeps within OPENAI_MAX_CHUNK_SECONDS + 30.
 */
const OPENAI_PLANNED_CHUNK_SECONDS = 300;

export async function transcribeWithOpenAI(wavPath: string): Promise<AudioResult> {
  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey) {
    throw new Error("OPENAI_API_KEY environment variable is not set. Run video_setup to configure.");
  }

  const OpenAI = (await import("openai")).default;
  const client = new OpenAI({ apiKey });

  const audioFile = new File(
    [readFileSync(wavPath)],
    "audio.wav",
    { type: "audio/wav" },
  );

  const response = await client.audio.transcriptions.create({
    model: "whisper-1",
    file: audioFile,
    response_format: "verbose_json",
    timestamp_granularities: ["segment"],
  });

  const transcription: TranscriptionSegment[] = (response.segments || []).map((seg: any) => ({
    start: formatHMS(seg.start),
    end: formatHMS(seg.end),
    text: seg.text.trim(),
  }));

  return {
    backend: "openai",
    transcription,
    audio_tags: [],
    full_analysis: null,
  };
}

export interface OpenAISlice {
  startTime?: string;
  endTime?: string;
}

export interface OpenAIDeps {
  getMetadata?: typeof getVideoMetadata;
  extract?: typeof extractAudio;
  transcribe?: (wavPath: string) => Promise<AudioResult>;
  silenceDetector?: SilenceDetector;
}

/** Splits [start, end) into equal pieces no longer than maxSeconds. */
export function fixedChunks(start: number, end: number, maxSeconds: number): ChunkPlan[] {
  const total = Math.max(1, Math.ceil((end - start) / maxSeconds));
  const size = (end - start) / total;
  return Array.from({ length: total }, (_, index) => {
    const chunkStart = start + index * size;
    return {
      start: chunkStart,
      actual_start: chunkStart,
      end: index === total - 1 ? end : chunkStart + size,
      index,
      total,
      clean_cut: false,
    };
  });
}

/**
 * Transcribes a video's audio (or a slice of it) with the OpenAI API,
 * splitting it into pieces under the upload limit when it is long.
 * Timestamps are relative to the slice start, like the other backends.
 */
export async function analyzeWithOpenAI(
  videoPath: string,
  config: Config,
  slice: OpenAISlice = {},
  deps: OpenAIDeps = {},
): Promise<AudioResult> {
  const getMetadata = deps.getMetadata ?? getVideoMetadata;
  const extract = deps.extract ?? extractAudio;
  const transcribe = deps.transcribe ?? transcribeWithOpenAI;

  const tmpDir = mkdtempSync(join(tmpdir(), "cvv-openai-"));
  try {
    const metadata = await getMetadata(videoPath);
    const sliceStart = slice.startTime ? parseHMS(slice.startTime) : 0;
    const sliceEnd = slice.endTime
      ? Math.min(parseHMS(slice.endTime), metadata.duration_seconds || Infinity)
      : metadata.duration_seconds;

    if (sliceEnd - sliceStart <= OPENAI_MAX_CHUNK_SECONDS) {
      const wavPath = await extract(videoPath, tmpDir, slice);
      return await transcribe(wavPath);
    }

    // Long audio. For the whole file, cut at silences like the Gemini path;
    // for a slice, cut into equal pieces.
    let chunks: ChunkPlan[];
    const warnings: ChunkWarning[] = [];
    if (!slice.startTime && !slice.endTime) {
      const plan = await planChunks(
        videoPath,
        metadata.duration_seconds,
        { ...config, audio_chunk_size_seconds: OPENAI_PLANNED_CHUNK_SECONDS, audio_chunk_overlap_seconds: 0 },
        deps.silenceDetector,
      );
      chunks = plan.chunks;
      warnings.push(...plan.warnings);
    } else {
      chunks = fixedChunks(sliceStart, sliceEnd, OPENAI_MAX_CHUNK_SECONDS);
    }

    const transcription: TranscriptionSegment[] = [];
    // One chunk at a time: keeps memory and API rate use low.
    for (const chunk of chunks) {
      const range = `${formatHMS(chunk.start)}-${formatHMS(chunk.end)}`;
      const wavPath = await extract(videoPath, tmpDir, {
        startTime: formatHMS(chunk.actual_start),
        endTime: formatHMS(chunk.end),
        filename: `chunk-${chunk.index}.wav`,
      });
      // Timestamps in the result are relative to the chunk's own start;
      // the chunk's start was rounded down to a whole second by formatHMS.
      const chunkOffset = Math.floor(chunk.actual_start) - sliceStart;

      let result: AudioResult | null = null;
      let lastError = "";
      for (let attempt = 0; attempt < 2 && !result; attempt++) {
        try {
          result = await transcribe(wavPath);
        } catch (err) {
          lastError = err instanceof Error ? err.message : String(err);
          if (attempt === 0) {
            warnings.push({ chunk_index: chunk.index, chunk_total: chunk.total, time_range: range, event: "retry", detail: lastError });
          }
        }
      }
      rmSync(wavPath, { force: true });

      if (result) {
        for (const seg of result.transcription) {
          transcription.push({
            ...seg,
            start: formatHMS(Math.max(0, parseHMS(seg.start) + chunkOffset)),
            end: formatHMS(Math.max(0, parseHMS(seg.end) + chunkOffset)),
          });
        }
      } else {
        transcription.push({
          start: formatHMS(chunk.start - sliceStart),
          end: formatHMS(chunk.end - sliceStart),
          text: "[transcription failed for this segment after retry]",
        });
        warnings.push({ chunk_index: chunk.index, chunk_total: chunk.total, time_range: range, event: "failed", detail: lastError });
      }
    }

    return {
      backend: "openai",
      transcription,
      audio_tags: [],
      full_analysis: null,
      warnings: warnings.length > 0 ? warnings : undefined,
    };
  } finally {
    rmSync(tmpDir, { recursive: true, force: true });
  }
}
