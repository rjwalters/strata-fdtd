import { isTauri } from "@tauri-apps/api/core";

export type LogLevel = "debug" | "info" | "warn" | "error";

export interface LogEntry {
  timestamp: string;
  level: LogLevel;
  category: string;
  message: string;
}

export interface InstallDebugLoggerOptions {
  autoWriteOnError?: boolean;
  persistToLocalStorage?: boolean;
}

export interface GetLogsOptions {
  levels?: LogLevel[];
}

type ConsoleMethodName = "debug" | "info" | "log" | "warn" | "error";

const LOG_LEVELS: readonly LogLevel[] = ["debug", "info", "warn", "error"];
const CAPTURED_CONSOLE: readonly [ConsoleMethodName, LogLevel][] = [
  ["debug", "debug"],
  ["info", "info"],
  ["log", "info"],
  ["warn", "warn"],
  ["error", "error"],
];
const MAX_ENTRIES = 2000;
const MAX_MESSAGE_LENGTH = 4000;
const STORAGE_KEY = "strata-debug-logs";
const PERSIST_DELAY_MS = 250;
const AUTO_WRITE_MIN_INTERVAL_MS = 1000;

const originalConsole: Record<ConsoleMethodName, (...data: unknown[]) => void> = {
  debug: console.debug.bind(console),
  info: console.info.bind(console),
  log: console.log.bind(console),
  warn: console.warn.bind(console),
  error: console.error.bind(console),
};

function truncate(message: string): string {
  return message.length > MAX_MESSAGE_LENGTH
    ? `${message.slice(0, MAX_MESSAGE_LENGTH)}... [truncated]`
    : message;
}

function formatArg(value: unknown): string {
  try {
    if (value instanceof Error) {
      return truncate(value.stack || `${value.name}: ${value.message}`);
    }
    if (typeof value === "string") return truncate(value);
    const json = JSON.stringify(value);
    return truncate(json === undefined ? String(value) : json);
  } catch {
    return "[unserializable]";
  }
}

function formatArgs(args: readonly unknown[]): string {
  return args.map(formatArg).join(" ");
}

function isLogLevel(value: unknown): value is LogLevel {
  return typeof value === "string" && (LOG_LEVELS as readonly string[]).includes(value);
}

function isLogEntry(value: unknown): value is LogEntry {
  if (typeof value !== "object" || value === null) return false;
  const record = value as Record<string, unknown>;
  return (
    typeof record.timestamp === "string" &&
    isLogLevel(record.level) &&
    typeof record.category === "string" &&
    typeof record.message === "string"
  );
}

function fileTimestamp(): string {
  return new Date().toISOString().replace(/[:.]/g, "-");
}

function triggerDownload(filename: string, text: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: "text/plain" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export class DebugLogger {
  private entries: LogEntry[] = [];
  private perfStarts = new Map<string, number>();
  private installed = false;
  private persist = false;
  private persistTimer: number | undefined;
  private lastAutoWrite = 0;

  debug(category: string, ...args: unknown[]): void {
    this.log("debug", category, args);
  }

  info(category: string, ...args: unknown[]): void {
    this.log("info", category, args);
  }

  warn(category: string, ...args: unknown[]): void {
    this.log("warn", category, args);
  }

  error(category: string, ...args: unknown[]): void {
    this.log("error", category, args);
  }

  getLogs(options?: GetLogsOptions): LogEntry[] {
    const levels = options?.levels;
    const entries = levels
      ? this.entries.filter((entry) => levels.includes(entry.level))
      : this.entries;
    return entries.map((entry) => ({ ...entry }));
  }

  getLogsAsText(options?: GetLogsOptions): string {
    const entries = this.getLogs(options);
    const lines = entries.map(
      (entry) => `${entry.timestamp} [${entry.level}] [${entry.category}] ${entry.message}`
    );
    return [
      "# Strata FDTD debug log",
      `# exported ${new Date().toISOString()} (${entries.length} entries)`,
      "",
      ...lines,
    ].join("\n");
  }

  clear(): void {
    this.entries = [];
    this.perfStarts.clear();
    this.persistNow();
  }

  startTiming(label: string): void {
    this.perfStarts.set(label, performance.now());
  }

  endTiming(label: string): void {
    const start = this.perfStarts.get(label);
    if (start === undefined) {
      this.log("warn", "perf", [`perfEnd("${label}") has no matching perfStart`]);
      return;
    }
    this.perfStarts.delete(label);
    this.log("info", "perf", [`${label}: ${(performance.now() - start).toFixed(1)}ms`]);
  }

  async writeLogsToFile(): Promise<string> {
    return this.exportLogs();
  }

  async downloadLogs(): Promise<string> {
    return this.exportLogs();
  }

  install(options: InstallDebugLoggerOptions): void {
    if (this.installed) return;
    this.installed = true;

    for (const [method, level] of CAPTURED_CONSOLE) {
      const original = originalConsole[method];
      const capture = (...args: unknown[]): void => {
        original(...args);
        this.captureConsole(level, args);
      };
      console[method] = capture;
    }

    if (options.persistToLocalStorage) {
      this.persist = true;
      this.restore();
      window.addEventListener("pagehide", () => this.persistNow());
    }

    if (options.autoWriteOnError) {
      window.addEventListener("error", (event) => this.onWindowError(event));
      window.addEventListener("unhandledrejection", (event) => this.onUnhandledRejection(event));
    }

    window.debugLogger = this;
  }

  private log(level: LogLevel, category: string, args: readonly unknown[]): void {
    this.push(level, category, formatArgs(args));
    originalConsole[level](`[${category}]`, ...args);
  }

  private captureConsole(level: LogLevel, args: readonly unknown[]): void {
    try {
      this.push(level, "console", formatArgs(args));
    } catch {
      this.push(level, "console", "[failed to capture console arguments]");
    }
  }

  private push(level: LogLevel, category: string, message: string): void {
    this.entries.push({ timestamp: new Date().toISOString(), level, category, message });
    if (this.entries.length > MAX_ENTRIES) {
      this.entries.splice(0, this.entries.length - MAX_ENTRIES);
    }
    this.schedulePersist();
  }

  private onWindowError(event: ErrorEvent): void {
    this.push("error", "window", formatArgs([event.error ?? event.message]));
    this.autoWrite();
  }

  private onUnhandledRejection(event: PromiseRejectionEvent): void {
    this.push("error", "unhandledrejection", formatArgs([event.reason]));
    this.autoWrite();
  }

  private autoWrite(): void {
    const now = Date.now();
    if (now - this.lastAutoWrite < AUTO_WRITE_MIN_INTERVAL_MS) return;
    this.lastAutoWrite = now;
    this.exportLogs().catch(() => undefined);
  }

  private async exportLogs(): Promise<string> {
    const filename = `strata-debug-${fileTimestamp()}.log`;
    const text = this.getLogsAsText();
    if (isTauri()) {
      const [{ writeTextFile }, { desktopDir, join }] = await Promise.all([
        import("@tauri-apps/plugin-fs"),
        import("@tauri-apps/api/path"),
      ]);
      await writeTextFile(await join(await desktopDir(), filename), text);
    } else {
      triggerDownload(filename, text);
    }
    return filename;
  }

  private restore(): void {
    const stored = this.readStoredEntries();
    if (stored.length > 0) {
      this.entries.push(...stored);
      this.log("info", "logger", [`Restored ${stored.length} entries from the previous session`]);
    }
  }

  private readStoredEntries(): LogEntry[] {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return [];
      const parsed: unknown = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed.filter(isLogEntry) : [];
    } catch {
      return [];
    }
  }

  private schedulePersist(): void {
    if (!this.persist) return;
    window.clearTimeout(this.persistTimer);
    this.persistTimer = window.setTimeout(() => {
      this.persistTimer = undefined;
      this.persistNow();
    }, PERSIST_DELAY_MS);
  }

  private persistNow(): void {
    if (!this.persist) return;
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(this.entries));
    } catch {
      return;
    }
  }
}

export const debugLogger = new DebugLogger();

export function installDebugLogger(options: InstallDebugLoggerOptions = {}): DebugLogger {
  debugLogger.install(options);
  return debugLogger;
}

export function perfStart(label: string): void {
  debugLogger.startTiming(label);
}

export function perfEnd(label: string): void {
  debugLogger.endTiming(label);
}

declare global {
  interface Window {
    debugLogger: DebugLogger;
  }
}
