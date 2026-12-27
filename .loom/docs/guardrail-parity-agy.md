# Guardrail Parity: Google Antigravity CLI (`agy`)

This is the **guardrail-parity document** for the Google Antigravity CLI
(`agy`) runtime adapter (`defaults/scripts/spawn-agy.sh` +
`defaults/hooks/guard-agy-bridge.sh`), per contract point 6 of
[`runtime-adapters.md`](runtime-adapters.md). It maps **Loom guard *intent* →
Antigravity enforcement mechanism**, documents the camelCase `hooks.json` bridge,
and names the residual boundaries where enforcement still relies on host or
process guarantees.

> **Path convention.** This file lives at
> `defaults/docs/guardrail-parity-agy.md` in the Loom source repo and cites
> `defaults/` paths. A consumer install maps `defaults/docs/` → `.loom/docs/`,
> so the installed copy is `.loom/docs/guardrail-parity-agy.md`.

**Contents**

- [Tier status](#tier-status)
- [Enforcement mechanisms (Antigravity CLI)](#enforcement-mechanisms-antigravity-cli)
- [Loom guard intent → agy hook bridge](#loom-guard-intent--agy-hook-bridge)
- [Provisioning and launch-time environment](#provisioning-and-launch-time-environment)
- [Residual gaps](#residual-gaps)

## Tier status

**`agy` is tier-2: hook-guarded native harness (`guard-agy-bridge.sh`).**
Promoted from tier-3 generic passthrough in issue #17277, `defaults/runtimes/agy.json`
declares:

- `tier: 2` (`"hook-guarded native harness"`)
- `capabilities`: `mcp: "yes"`, `subagents: "yes"`, `hooks: "partial"`,
  `skills: "yes"`, `worktreeIsolation: "yes"`, `loomControl: "yes"`
- `launch`: `cliBin: "agy"`, `promptFlag: "-p"`, `modelFlag: "--model"`,
  `effortFlag: "--effort"`

`hooks` stays `"partial"` intentionally because Antigravity fails **open** when
a hook is killed after its timeout (`SIGKILL`) or exits without valid JSON; see
[Residual gaps](#residual-gaps) below.

## Enforcement mechanisms (Antigravity CLI)

| Mechanism | What it controls | How the adapter drives it |
|---|---|---|
| `.agents/hooks.json` (`"loom-guards"`) | Repository-scoped `PreToolUse` (`matcher: "*"`) and `Stop` hooks executed by Antigravity with working directory `.agents/`. | Provisioned/merged idempotently by `loom-daemon init` (`scaffolding.rs`), daemon/fleet resync (`payload/surfaces.rs`), and `resync-installed.sh` pointing at `../.loom/hooks/guard-agy-bridge.sh`, preserving sibling top-level bundles such as `"repo-skills-handoff"`. |
| `$AGY_HOME/.gemini/config/hooks.json` (`"loom-guards"`) | Per-launch `PreToolUse`, `Stop`, and `PreInvocation` hooks inside the isolated `HOME` created by `spawn-agy.sh`. | Written per launch (mode `0600`) in default Tier-2 mode with quoted absolute bridge and `--project-root` paths; launch fails closed (exit 78) if `guard-agy-bridge.sh` is missing or unreadable. |
| `--settings <AGY_HOME>/settings.json` + `$AGY_HOME/.gemini/antigravity-cli/settings.json` | Tool execution policy (`toolPermission: "request-review"`) and `permissions.allow` / `permissions.deny`. | Default Tier-2 mode allows scoped workspace/worktree `read_file` & `write_file` plus guarded `command(*)` so Curator/Guide/Champion/Auditor (`gh`, `loom-daemon`) and Builder/Doctor/Judge run native tools through `guard-agy-bridge.sh`. |
| `--sandbox` | Antigravity terminal sandbox (userns/bubblewrap when host kernel allows). | Always passed on the CLI argv (operators cannot pass `--sandbox=false`). |
| `AGY_CLI_DISABLE_AUTO_UPDATE=true` | Prevents background binary auto-update from replacing pinned CLI builds mid-run. | Exported by default (`env > adapter`). |
| `--native-mcp` / `LOOM_AGY_CONTAINMENT=native-mcp` | Legacy Tier-3 opt-in containment (#16158). | Opt-in fallback keeping `write_file(*)` / `command(*)` denied and routing worker roles with `LOOM_WORKTREE_PATH` through `loom-daemon native-mcp` via `.gemini/config/mcp_config.json`. |

## Loom guard intent → agy hook bridge

Antigravity uses camelCase protojson payloads and its own built-in tool names.
`defaults/hooks/guard-agy-bridge.sh` sits at the hook boundary so **every Loom
policy stays single-source** in the existing guard scripts:

```text
Antigravity hooks.json event (JSON on stdin; camelCase or snake_case spelling)
   │  { cwd, conversationId, hookEventName,
   │    toolCall: { id, name, args }, continuationActive | continuation_active }
   ▼
defaults/hooks/guard-agy-bridge.sh
   ├─ PreToolUse (FAIL-CLOSED via EXIT trap)
   │    ├─ roll-pause.sh (when LOOM_DAEMON_ITEM_ID is set)
   │    ├─ run_command / Bash / shell / manage_task(send_input) / loom_bash
   │    │     → { tool_name:"Bash", tool_input:{command}, cwd }
   │    │     → guard-loom-workflow.sh + guard-destructive.sh
   │    ├─ edit_file / write_file / loom_write / loom_edit
   │    │     → { tool_name:"Edit"|"Write", tool_input:{file_path}, cwd }
   │    │     → guard-worktree-paths.sh (canonicalized path)
   │    └─ mcp__loom__* / mcp_loom_* / loom_* / call_mcp_tool(ServerName=="loom")
   │          → { tool_name:"mcp__loom__<suffix>", tool_input:<args>, cwd }
   │          → guard-mcp-tools.sh
   ├─ Stop (fail-open `{}`)
   │    └─ continuationActive / continuation_active != true → guard-uncommitted-work.sh
   │         (translates {"decision":"block"} → {"decision":"continue"})
   └─ PreInvocation (fail-open `{}`)
        └─ non-empty lastUserInput → methodology-inject.sh + skill-router.sh
             (translates additionalContext → injectSteps[0].systemMessage)
```

### Tool & decision contract

| Antigravity signal / outcome | Bridge behavior |
|---|---|
| Internal crash, empty stdin, missing `jq`, invalid JSON, missing `toolCall.name` / target path / command, or trapped signal (`EXIT`, `TERM`, `INT`, `HUP`) on `PreToolUse` | Emits `{"decision":"deny","reason":"guard-agy-bridge internal error (fail-closed): ..."}` and exits `0` (Antigravity treats non-zero hook exits as allow, so exit `0` + JSON `deny` is mandatory for fail-closed behavior). |
| Underlying guard returns `deny` | Emits `{"decision":"deny","reason":"..."}` and exits `0`. |
| Underlying guard returns `ask` | In headless/role/sweep runs (`LOOM_HEADLESS_SESSION`, `LOOM_ROLE`, or `LOOM_SWEEP_ID` set), upgrades to `{"decision":"deny","reason":"BLOCKED ..."}`; in interactive attended sessions, passes through `{"decision":"ask","reason":"..."}`. Hard `deny` from a later guard still wins over an earlier `ask`. |
| Underlying guard allows (or non-mutating / non-loom tool) | Emits `{"decision":"allow"}` and exits `0`. |
| `Stop` blocked by `guard-uncommitted-work.sh` | When `continuationActive` (or `continuation_active`) is not `true`, translates `decision: "block"` → `{"decision":"continue","reason":"..."}`. |
| `PreInvocation` context available | Emits `{"injectSteps":[{"systemMessage":{"systemMessage":"..."}}]}` when `lastUserInput` yields context, else `{}`. |

## Provisioning and launch-time environment

1. **Consumer repository hook provisioning:** `loom-daemon init`
   (`loom-daemon/src/init/scaffolding.rs`), daemon/fleet resync
   (`loom-daemon/src/init/payload/surfaces.rs`), and
   `defaults/scripts/resync-installed.sh` copy `defaults/hooks/guard-agy-bridge.sh`
   into `.loom/hooks/guard-agy-bridge.sh` and idempotently merge `"loom-guards"`
   into `.agents/hooks.json` with command `"../.loom/hooks/guard-agy-bridge.sh"`
   (relative to `.agents/`, where Antigravity executes repo hook commands),
   leaving sibling top-level keys untouched and skipping symlinks, gitignored
   paths, or invalid JSON files safely.
2. **Per-launch `spawn-agy.sh` environment:**
   - Exports `LOOM_AGENT_SESSION_PID="$$"` (and `LOOM_HEADLESS_SESSION=1` for
     headless `-p`/`--prompt` launches when unset).
   - Forwards non-secret git/forge settings across the isolated `HOME` boundary:
     sets `GIT_CONFIG_GLOBAL` to `$ORIG_HOME/.gitconfig` (or `.config/git/config`)
     when unset, preserves `GH_CONFIG_DIR` / `LOOM_GH_GATEWAY_DIR` (falling back
     to `$ORIG_HOME/.config/gh`), and prepends `loom-daemon gh-shim path` onto
     `PATH` when available (`LOOM_GH_SHIM != 0`).
   - Seeds `$AGY_HOME/.gemini/antigravity-cli/antigravity-oauth-token` (copied
     read-only `0400`) when `GEMINI_API_KEY` is unset and the caller's real
     HOME holds an OAuth token, omitting `"modelProvider": "gemini"` from
     `settings.json` in that keyless OAuth case.
   - Forwards `--effort` / `LOOM_EFFORT` cleanly past `spawn-generic.sh` using
     a `--` separator so model reasoning effort settings reach `agy`.

## Residual gaps

- **Timeout / `SIGKILL` fails open (`hooks: "partial"`):** Antigravity's hook
  engine fails open on hook timeout (`SIGKILL`), empty stdout, or non-zero exit
  code. `guard-agy-bridge.sh`'s `EXIT` trap guarantees fail-closed JSON `deny` on
  internal errors, crashes, missing binaries, and catchable signals (`TERM`,
  `INT`, `HUP`), but an untrappable `SIGKILL` after a hook timeout leaves no
  output and allows the tool call. Keep hook invocations fast and avoid blocking
  network calls inside `PreToolUse`.
- **No dedicated session container wiring yet:** `spawn-agy.sh` passes
  `--sandbox`, whose availability depends on host kernel user-namespace settings
  (`kernel.apparmor_restrict_unprivileged_userns`), and does not yet wrap `agy`
  in a Docker session container like Claude or Codex (`container` / sealed
  session isolation).
- **Live multi-turn Builder/Judge canary parity:** Mocked CLI, hook-bridge,
  resync, scaffolding, and capability-admission tests run in CI (`test-guard-agy-bridge.sh`,
  `test-spawn-agy.sh`, `test-spawn-agy-daemon-floor.sh`,
  `test-check-runtime-capabilities.sh`, `worker_spawn_api_keys.rs`); periodic
  live CLI verification against new `agy` releases remains recommended before
  considering Tier-1 promotion.
