import { describe, it, expect, beforeEach, afterEach } from "vitest";
import { ConfigError, loadConfig, saveConfig, defaultConfig } from "../src/config.js";
import { existsSync, mkdirSync, rmSync, writeFileSync } from "fs";
import { join } from "path";
import { tmpdir } from "os";

const TEST_DIR = join(tmpdir(), "cvv-test-" + Date.now());

describe("config", () => {
  beforeEach(() => {
    mkdirSync(TEST_DIR, { recursive: true });
  });

  afterEach(() => {
    rmSync(TEST_DIR, { recursive: true, force: true });
  });

  it("returns default config when no file exists", () => {
    const config = loadConfig(join(TEST_DIR, "config.json"));
    expect(config.backend).toBe("unconfigured");
    expect(config.frame_mode).toBe("images");
    expect(config.frame_format).toBe("jpeg");
    expect(config.frame_resolution).toBe(512);
    expect(config.default_fps).toBe("auto");
    expect(config.max_frames).toBe(100);
    expect(config.whisper_engine).toBe("cpp");
    expect(config.frame_describer_model).toBe("sonnet");
  });

  it("saves and loads config", () => {
    const configPath = join(TEST_DIR, "config.json");
    const custom = { ...defaultConfig, backend: "local" as const, frame_resolution: 768 };
    saveConfig(configPath, custom);
    const loaded = loadConfig(configPath);
    expect(loaded.backend).toBe("local");
    expect(loaded.frame_resolution).toBe(768);
  });

  it("merges partial config with defaults", () => {
    const configPath = join(TEST_DIR, "config.json");
    writeFileSync(configPath, JSON.stringify({ backend: "openai" }));
    const loaded = loadConfig(configPath);
    expect(loaded.backend).toBe("openai");
    expect(loaded.frame_mode).toBe("images");
    expect(loaded.frame_format).toBe("jpeg");
    expect(loaded.max_frames).toBe(100);
  });

  it("returns new defaults for enable_index and session_max_age_days", () => {
    const config = loadConfig(join(TEST_DIR, "config.json"));
    expect(config.enable_index).toBe(false);
    expect(config.session_max_age_days).toBe(7);
    expect(config.downloads_max_age_days).toBe(7);
  });

  it("preserves enable_index when set", () => {
    const configPath = join(TEST_DIR, "config.json");
    writeFileSync(configPath, JSON.stringify({ enable_index: true }));
    const loaded = loadConfig(configPath);
    expect(loaded.enable_index).toBe(true);
    expect(loaded.session_max_age_days).toBe(7);
    expect(loaded.downloads_max_age_days).toBe(7);
  });

  it("returns defaults for new audio fields", () => {
    const config = loadConfig(join(TEST_DIR, "config.json"));
    expect(config.audio_model).toBe("gemini-3-flash-preview");
    expect(config.audio_max_output_tokens).toBe(65536);
    expect(config.audio_chunk_trigger_seconds).toBe(1200);
    expect(config.audio_chunk_size_seconds).toBe(600);
    expect(config.audio_chunk_overlap_seconds).toBe(0);
  });

  it("preserves audio_model override when set", () => {
    const configPath = join(TEST_DIR, "config.json");
    writeFileSync(configPath, JSON.stringify({ audio_model: "gemini-3.1-pro-preview" }));
    const loaded = loadConfig(configPath);
    expect(loaded.audio_model).toBe("gemini-3.1-pro-preview");
    expect(loaded.audio_max_output_tokens).toBe(65536);
  });
});

describe("config errors", () => {
  const dir = join(tmpdir(), "cvv-config-errors-" + Date.now());
  const configPath = join(dir, "config.json");

  beforeEach(() => mkdirSync(dir, { recursive: true }));
  afterEach(() => rmSync(dir, { recursive: true, force: true }));

  it("throws a ConfigError naming the file when it is not valid JSON", () => {
    writeFileSync(configPath, '{ "backend": "local", }');
    expect(() => loadConfig(configPath)).toThrow(ConfigError);
    expect(() => loadConfig(configPath)).toThrow(configPath);
  });

  it("names settings with values of the wrong type", () => {
    writeFileSync(configPath, JSON.stringify({ backend: "whisper", max_frames: "lots" }));
    expect(() => loadConfig(configPath)).toThrow(/"backend".*"max_frames"/);
  });

  it("rejects a file that is not a JSON object", () => {
    writeFileSync(configPath, "[1, 2]");
    expect(() => loadConfig(configPath)).toThrow(/JSON object/);
  });

  it("keeps unknown keys so newer config files still load", () => {
    writeFileSync(configPath, JSON.stringify({ backend: "local", future_setting: 1 }));
    expect((loadConfig(configPath) as unknown as Record<string, unknown>).future_setting).toBe(1);
  });
});
