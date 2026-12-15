import { readFileSync, writeFileSync, mkdirSync } from "fs";
import { existsSync } from "fs";
import { dirname } from "path";
import { z } from "zod";
import type { Config } from "./types.js";

export const defaultConfig: Config = {
  backend: "unconfigured",
  whisper_engine: "cpp",
  whisper_model: "auto",
  whisper_at: false,
  frame_mode: "images",
  frame_format: "jpeg",
  frame_resolution: 512,
  default_fps: "auto",
  max_frames: 100,
  frame_describer_model: "sonnet",
  enable_index: false,
  session_max_age_days: 7,
  downloads_max_age_days: 7,
  audio_model: "gemini-3-flash-preview",
  audio_max_output_tokens: 65536,
  audio_chunk_trigger_seconds: 1200,
  audio_chunk_size_seconds: 600,
  audio_chunk_overlap_seconds: 0,
};

// Type checks for each known setting. Unknown keys are kept as-is so a
// config written by a newer version still loads.
const configFieldSchemas: { [K in keyof Config]: z.ZodType<Config[K]> } = {
  backend: z.enum(["gemini-api", "local", "openai", "youtube-captions", "unconfigured", "none"]),
  whisper_engine: z.enum(["cpp", "python"]),
  whisper_model: z.enum(["tiny", "base", "small", "medium", "large-v3-turbo", "large-v3", "auto"]),
  whisper_at: z.boolean(),
  frame_mode: z.enum(["images", "descriptions"]),
  frame_format: z.enum(["jpeg", "png", "webp"]),
  frame_resolution: z.number().positive(),
  default_fps: z.union([z.number().positive(), z.literal("auto")]),
  max_frames: z.number().int().positive(),
  frame_describer_model: z.enum(["opus", "sonnet", "haiku"]),
  enable_index: z.boolean(),
  session_max_age_days: z.number().nonnegative(),
  downloads_max_age_days: z.number().nonnegative(),
  audio_model: z.string().min(1),
  audio_max_output_tokens: z.number().int().positive(),
  audio_chunk_trigger_seconds: z.number().positive(),
  audio_chunk_size_seconds: z.number().positive(),
  audio_chunk_overlap_seconds: z.number().nonnegative(),
};

export class ConfigError extends Error {
  constructor(configPath: string, problem: string) {
    super(
      `The settings file ${configPath} could not be used: ${problem}. ` +
        "Fix or delete the file, or run /setup-video-vision to write a new one.",
    );
    this.name = "ConfigError";
  }
}

/**
 * Loads the config, filling missing settings with defaults. Throws a
 * ConfigError naming the file and the problem when it is not valid JSON or a
 * setting has the wrong type.
 */
export function loadConfig(configPath: string): Config {
  if (!existsSync(configPath)) {
    return { ...defaultConfig };
  }

  let raw: unknown;
  try {
    raw = JSON.parse(readFileSync(configPath, "utf-8"));
  } catch (err) {
    throw new ConfigError(configPath, `it is not valid JSON (${err instanceof Error ? err.message : String(err)})`);
  }
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    throw new ConfigError(configPath, "it must contain a JSON object");
  }

  const problems: string[] = [];
  for (const [key, schema] of Object.entries(configFieldSchemas)) {
    if (!(key in raw)) continue;
    const value = (raw as Record<string, unknown>)[key];
    if (!schema.safeParse(value).success) {
      problems.push(`"${key}" has an invalid value ${JSON.stringify(value)}`);
    }
  }
  if (problems.length > 0) {
    throw new ConfigError(configPath, problems.join("; "));
  }

  return { ...defaultConfig, ...(raw as Partial<Config>) };
}

export function saveConfig(configPath: string, config: Config): void {
  const dir = dirname(configPath);
  if (!existsSync(dir)) {
    mkdirSync(dir, { recursive: true });
  }
  writeFileSync(configPath, JSON.stringify(config, null, 2));
}
