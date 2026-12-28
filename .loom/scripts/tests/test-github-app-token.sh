#!/usr/bin/env bash
# test-github-app-token.sh - Unit tests for github-app-token.sh (#4430)
#
# Covers, per the issue's acceptance criteria, all without a live GitHub App:
#   - JWT construction: signature verifies against a generated test keypair,
#     iat backdated ~60s, exp within GitHub's 10-minute ceiling.
#   - Refresh-window logic (cache/re-mint decision).
#   - Cache file permissions (0600) and no-secret-in-output.
#   - Mechanism/fallback selection (config precedence: env beats config;
#     unconfigured/unreadable key -> not configured, never a hard error).
#
# Usage:
#   ./.loom/scripts/tests/test-github-app-token.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIB_DIR="$(cd "$SCRIPT_DIR/.." && pwd)/lib"

RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m'

TESTS_RUN=0
TESTS_PASSED=0
TESTS_FAILED=0

pass() {
    TESTS_RUN=$((TESTS_RUN + 1)); TESTS_PASSED=$((TESTS_PASSED + 1))
    echo -e "  ${GREEN}PASS${NC}: $1"
}
fail() {
    TESTS_RUN=$((TESTS_RUN + 1)); TESTS_FAILED=$((TESTS_FAILED + 1))
    echo -e "  ${RED}FAIL${NC}: $1"
    [[ -n "${2:-}" ]] && echo "    $2"
}

if ! command -v openssl >/dev/null 2>&1; then
    echo "SKIP: openssl not available -- cannot test JWT signing"
    exit 0
fi
if ! command -v jq >/dev/null 2>&1; then
    echo "SKIP: jq not available -- github-app-token.sh requires it"
    exit 0
fi

WORK_DIR=$(mktemp -d)
trap 'rm -rf "$WORK_DIR"' EXIT

# A throwaway RSA keypair -- generated fresh per test run, never committed,
# never used against a real GitHub App.
KEY_PATH="$WORK_DIR/test-app-key.pem"
PUB_PATH="$WORK_DIR/test-app-key.pub.pem"
openssl genrsa -out "$KEY_PATH" 2048 >/dev/null 2>&1
openssl rsa -in "$KEY_PATH" -pubout -out "$PUB_PATH" >/dev/null 2>&1
chmod 600 "$KEY_PATH"

# Isolate the token cache from the real $HOME for the whole test run.
export LOOM_GITHUB_APP_CACHE_DIR="$WORK_DIR/cache"

# Source the library under test.
# shellcheck source=../lib/github-app-token.sh
source "$LIB_DIR/github-app-token.sh"

# ============================================================================
# Mechanism / fallback selection (config precedence, #4061-style)
# ============================================================================
echo "Testing github_app_configured (mechanism/fallback selection)..."

unset LOOM_GITHUB_APP_ID LOOM_GITHUB_APP_KEY_PATH 2>/dev/null || true
REPO_ROOT="$WORK_DIR/no-config-repo"
mkdir -p "$REPO_ROOT"
# REPO_ROOT alone only isolates config tiers 2-4 (legacy .loom/config.json,
# .loom-project/project.json, .loom-local/local.json) per config-resolver.sh's
# documented precedence. Tier 1 (private/shared defaults --
# $LOOM_CONFIG_DEFAULTS_FILE, else ~/.local/share/loom/config/defaults.json)
# is host-global and must be explicitly disabled too (#5441), matching the
# LOOM_CONFIG_DEFAULTS_FILE="" idiom used elsewhere (e.g.
# test-config-resolver.sh) -- otherwise a host with real forge.githubApp
# defaults provisioned (e.g. for fleet dispatch) spuriously fails this case.
if ! (REPO_ROOT="$REPO_ROOT" LOOM_CONFIG_DEFAULTS_FILE="" github_app_configured); then
    pass "unconfigured (no env, no config) -> github_app_configured fails, i.e. fallback path"
else
    fail "unconfigured should NOT report configured"
fi

LOOM_GITHUB_APP_ID="12345" LOOM_GITHUB_APP_KEY_PATH="$KEY_PATH" \
  REPO_ROOT="$REPO_ROOT" bash -c "
    source '$LIB_DIR/github-app-token.sh'
    github_app_configured
  "
if [[ $? -eq 0 ]]; then
    pass "env LOOM_GITHUB_APP_ID + LOOM_GITHUB_APP_KEY_PATH -> configured"
else
    fail "env-configured app should report configured"
fi

# Config file precedence: env absent, config supplies both keys.
CONFIG_REPO="$WORK_DIR/config-repo"
mkdir -p "$CONFIG_REPO/.loom"
cat > "$CONFIG_REPO/.loom/config.json" <<EOF
{"forge":{"githubApp":{"appId":"99999","privateKeyPath":"$KEY_PATH"}}}
EOF
unset LOOM_GITHUB_APP_ID LOOM_GITHUB_APP_KEY_PATH 2>/dev/null || true
if (REPO_ROOT="$CONFIG_REPO" bash -c "
    source '$LIB_DIR/github-app-token.sh'
    github_app_configured && [[ \"\$_GH_APP_ID\" == '99999' ]]
  "); then
    pass "config forge.githubApp.{appId,privateKeyPath} resolves when env is absent"
else
    fail "config-sourced app id/key path should resolve"
fi

# Env beats config: env app id should win over the config file's app id.
if (LOOM_GITHUB_APP_ID="11111" REPO_ROOT="$CONFIG_REPO" bash -c "
    source '$LIB_DIR/github-app-token.sh'
    github_app_configured && [[ \"\$_GH_APP_ID\" == '11111' ]]
  "); then
    pass "env LOOM_GITHUB_APP_ID beats config forge.githubApp.appId"
else
    fail "env app id should take precedence over config"
fi

# Unreadable key path -> not configured, with a remedy-naming message, never
# a hard failure (the caller sees this as 'fall back', not a crash).
UNREADABLE_KEY="$WORK_DIR/does-not-exist.pem"
if ! (LOOM_GITHUB_APP_ID="12345" LOOM_GITHUB_APP_KEY_PATH="$UNREADABLE_KEY" \
      bash -c "source '$LIB_DIR/github-app-token.sh'; github_app_configured"); then
    msg=$(LOOM_GITHUB_APP_ID="12345" LOOM_GITHUB_APP_KEY_PATH="$UNREADABLE_KEY" \
      bash -c "source '$LIB_DIR/github-app-token.sh'; github_app_configured || echo \"\$_GH_APP_LAST_ERROR\"")
    if [[ "$msg" == *"not readable"* ]]; then
        pass "unreadable private key -> not configured, remedy-naming message"
    else
        fail "expected a 'not readable' remedy message" "got: $msg"
    fi
else
    fail "unreadable private key should NOT report configured"
fi

# ============================================================================
# JWT construction: signature verifies against the test public key
# ============================================================================
echo "Testing github_app_jwt..."

export LOOM_GITHUB_APP_ID="424242"
export LOOM_GITHUB_APP_KEY_PATH="$KEY_PATH"

jwt=$(github_app_jwt)
if [[ -z "$jwt" ]]; then
    fail "github_app_jwt produced no output"
else
    signing_input="${jwt%.*}"
    signature_b64="${jwt##*.}"
    header_b64="${signing_input%%.*}"
    payload_b64="${signing_input#*.}"

    sig_file="$WORK_DIR/sig.bin"
    _github_app_b64url_decode_to_file "$signature_b64" "$sig_file"

    if printf '%s' "$signing_input" | openssl dgst -sha256 -verify "$PUB_PATH" -signature "$sig_file" >/dev/null 2>&1; then
        pass "JWT signature verifies against the test public key"
    else
        fail "JWT signature did NOT verify against the test public key"
    fi

    # Decode header/payload (base64url -> file -> read as text; these are
    # plain JSON, safe to read back into a bash variable unlike the raw
    # signature bytes above).
    header_file="$WORK_DIR/header.json"
    payload_file="$WORK_DIR/payload.json"
    _github_app_b64url_decode_to_file "$header_b64" "$header_file"
    _github_app_b64url_decode_to_file "$payload_b64" "$payload_file"

    alg=$(jq -r '.alg' "$header_file")
    typ=$(jq -r '.typ' "$header_file")
    if [[ "$alg" == "RS256" && "$typ" == "JWT" ]]; then
        pass "JWT header declares alg=RS256, typ=JWT"
    else
        fail "unexpected JWT header" "alg=$alg typ=$typ"
    fi

    iss=$(jq -r '.iss' "$payload_file")
    iat=$(jq -r '.iat' "$payload_file")
    exp=$(jq -r '.exp' "$payload_file")
    now=$(date +%s)
    if [[ "$iss" == "424242" ]]; then
        pass "JWT iss matches the configured app id"
    else
        fail "JWT iss mismatch" "expected 424242, got $iss"
    fi

    iat_skew=$((now - iat))
    if [[ "$iat_skew" -ge 55 && "$iat_skew" -le 90 ]]; then
        pass "JWT iat is backdated ~60s for clock-skew tolerance"
    else
        fail "JWT iat not backdated as expected" "now-iat=$iat_skew (want ~60)"
    fi

    lifetime=$((exp - iat))
    if [[ "$lifetime" -le 600 ]]; then
        pass "JWT lifetime is within GitHub's 10-minute ceiling"
    else
        fail "JWT lifetime exceeds the 10-minute ceiling" "lifetime=${lifetime}s"
    fi
fi

# ============================================================================
# Refresh-window logic
# ============================================================================
echo "Testing _github_app_needs_remint..."

future_epoch=$(( $(date +%s) + 3600 ))
if ! _github_app_needs_remint "$future_epoch"; then
    pass "token with 1h remaining -> no remint needed"
else
    fail "token with 1h remaining should NOT need a remint"
fi

soon_epoch=$(( $(date +%s) + 120 ))
if _github_app_needs_remint "$soon_epoch"; then
    pass "token with 2min remaining -> remint needed (<10min window)"
else
    fail "token with 2min remaining SHOULD need a remint"
fi

boundary_epoch=$(( $(date +%s) + 599 ))
if _github_app_needs_remint "$boundary_epoch"; then
    pass "token with 599s remaining -> remint needed (just inside the 10min window)"
else
    fail "token with 599s remaining SHOULD need a remint"
fi

if _github_app_needs_remint ""; then
    pass "malformed/empty expiry fails safe toward remint"
else
    fail "malformed/empty expiry should fail safe toward remint"
fi

# ============================================================================
# Cache: 0600 perms, correct round-trip, no secret in unrelated output
# ============================================================================
echo "Testing token cache..."

_github_app_write_cache "777" "ghs_supersecrettokenvalue1234567890" "2099-01-01T00:00:00Z"
cache_file="$(_github_app_cache_path "777")"
if [[ -f "$cache_file" ]]; then
    perms=$(stat -c '%a' "$cache_file" 2>/dev/null || stat -f '%Lp' "$cache_file" 2>/dev/null)
    if [[ "$perms" == "600" ]]; then
        pass "cache file written at 0600"
    else
        fail "cache file has wrong permissions" "got $perms, want 600"
    fi
else
    fail "cache file was not written"
fi

read_back=$(_github_app_read_cache "777")
cached_token=$(echo "$read_back" | jq -r '.token')
if [[ "$cached_token" == "ghs_supersecrettokenvalue1234567890" ]]; then
    pass "cache round-trips the token value"
else
    fail "cache round-trip mismatch" "got: $cached_token"
fi

# No-secret-in-output: the `status` CLI path (and JWT signing errors) must
# never leak a token/JWT/key value. Simulate a `get-token`-shaped diagnostic
# by asserting the last-error string never contains the private key's PEM
# body or the cached token above.
key_body=$(tail -n +2 "$KEY_PATH" | head -n 1)
status_output=$(LOOM_GITHUB_APP_ID="424242" LOOM_GITHUB_APP_KEY_PATH="$KEY_PATH" \
  bash "$LIB_DIR/github-app-token.sh" status)
if [[ "$status_output" != *"$key_body"* && "$status_output" != *"ghs_supersecrettokenvalue1234567890"* ]]; then
    pass "\`status\` CLI output contains no key/token material"
else
    fail "\`status\` output leaked secret material" "$status_output"
fi
status_status=$(echo "$status_output" | jq -r '.status')
if [[ "$status_status" == "configured" ]]; then
    pass "\`status\` CLI reports configured when app id + readable key are set"
else
    fail "\`status\` CLI should report configured" "$status_output"
fi

unset LOOM_GITHUB_APP_ID LOOM_GITHUB_APP_KEY_PATH
# Same tier-1 leak as the "unconfigured" case above (#5441): these `status`
# and `get-token` CLI invocations resolve config via REPO_ROOT (defaulted to
# the real repo here since it's unset), which only covers tiers 2-4. Disable
# tier 1 explicitly so a host with real forge.githubApp defaults provisioned
# doesn't spuriously fail these "not configured" assertions.
not_configured_output=$(LOOM_CONFIG_DEFAULTS_FILE="" bash "$LIB_DIR/github-app-token.sh" status)
not_configured_status=$(echo "$not_configured_output" | jq -r '.status')
if [[ "$not_configured_status" == "not_configured" ]]; then
    pass "\`status\` CLI reports not_configured with no app credentials"
else
    fail "\`status\` CLI should report not_configured" "$not_configured_output"
fi

get_token_output=$(LOOM_CONFIG_DEFAULTS_FILE="" bash "$LIB_DIR/github-app-token.sh" get-token owner/repo)
get_token_status=$(echo "$get_token_output" | jq -r '.status')
if [[ "$get_token_status" == "not_configured" ]]; then
    pass "\`get-token\` CLI falls back to not_configured (never a hard failure) when unconfigured"
else
    fail "\`get-token\` CLI should report not_configured when unconfigured" "$get_token_output"
fi

# ============================================================================
# Installation-id validation (#4456): a 2xx response missing/`null` `.id` must
# not be echoed (and thus never cached), and a pre-poisoned cache holding a
# non-numeric value must be treated as a miss (self-healing).
# ============================================================================
echo "Testing installation-id validation (#4456)..."

# Stub the network + JWT so these run without a live GitHub App. `curl` is
# dispatched on the request URL (its last argument); `github_app_jwt` is a
# constant so no signing is required.
STUB_INSTALL_BODY='{"id": 55}'
STUB_INSTALL_CODE='200'
export STUB_CURL_ARGV_LOG="$WORK_DIR/curl-argv.log"
: > "$STUB_CURL_ARGV_LOG"
curl() {
    local url=""
    printf '%s\n' "$*" >> "$STUB_CURL_ARGV_LOG"
    for _a in "$@"; do url="$_a"; done
    case "$url" in
        */installation) printf '%s\n%s' "$STUB_INSTALL_BODY" "$STUB_INSTALL_CODE" ;;
        */access_tokens) printf '%s\n%s' '{"token":"ghs_mintedvalue","expires_at":"2099-01-01T00:00:00Z"}' '200' ;;
        *) printf '%s\n%s' '{}' '404' ;;
    esac
}
github_app_jwt() { echo "fake.jwt.signature"; }

export LOOM_GITHUB_APP_ID="424242"
export LOOM_GITHUB_APP_KEY_PATH="$KEY_PATH"

# Credentials must never reach curl's argv (#10463): the stub records every
# invocation's argv; run both API helpers, then assert no Authorization header.
_github_app_api_get_installation "acme/widgets" >/dev/null 2>&1 || true
_github_app_api_mint_token "55" >/dev/null 2>&1 || true
if [[ -s "$STUB_CURL_ARGV_LOG" ]] && ! grep -q 'Authorization:\|fake\.jwt' "$STUB_CURL_ARGV_LOG"; then
    pass "curl argv carries no Authorization header or JWT (#10463)"
else
    fail "curl argv must not contain 'Authorization:' or the JWT" "$(cat "$STUB_CURL_ARGV_LOG")"
fi

# Valid numeric id -> echoed, success.
STUB_INSTALL_BODY='{"id": 55}'
if resolved_id=$(_github_app_api_get_installation "acme/widgets") && [[ "$resolved_id" == "55" ]]; then
    pass "installation resolve echoes a numeric id on a well-formed 2xx response"
else
    fail "well-formed 2xx installation response should echo the numeric id" "got: ${resolved_id:-<none>}"
fi

# 2xx body with `"id": null` -> must NOT echo, must return 1 with an error set.
# Run in the current shell (stdout redirected to a file, not command
# substitution) so the `_GH_APP_LAST_ERROR` the function sets is observable.
inst_out="$WORK_DIR/get-installation.out"
STUB_INSTALL_BODY='{"id": null}'
_GH_APP_LAST_ERROR=""
if _github_app_api_get_installation "acme/widgets" > "$inst_out" 2>/dev/null; then
    fail "2xx response with null id should fail, not succeed" "echoed: $(cat "$inst_out")"
else
    echoed=$(cat "$inst_out")
    if [[ "$echoed" != *"null"* && -n "$_GH_APP_LAST_ERROR" ]]; then
        pass "2xx response with null id -> returns 1, no 'null' echoed, error set"
    else
        fail "null id should not be echoed and must set _GH_APP_LAST_ERROR" "echoed='${echoed}' err='${_GH_APP_LAST_ERROR}'"
    fi
fi

# 2xx body with no `.id` field at all -> same rejection.
STUB_INSTALL_BODY='{"message":"Not Found"}'
_GH_APP_LAST_ERROR=""
if _github_app_api_get_installation "acme/widgets" > "$inst_out" 2>/dev/null; then
    fail "2xx response missing .id should fail" "echoed: $(cat "$inst_out")"
else
    if [[ -n "$_GH_APP_LAST_ERROR" ]]; then
        pass "2xx response missing .id -> returns 1 with error set"
    else
        fail "missing .id must set _GH_APP_LAST_ERROR"
    fi
fi

# Pre-poisoned cache holding the literal "null" -> treated as a miss and
# re-resolved (self-healing), so github_app_get_token still succeeds and the
# cache file is rewritten with the numeric id.
STUB_INSTALL_BODY='{"id": 55}'
poison_owner="poisoned"
# The cache path is keyed by (owner, app id) (#5912); `github_app_get_token`
# below runs in a command-substitution SUBSHELL, where `github_app_configured`
# populates `_GH_APP_ID` from the exported `LOOM_GITHUB_APP_ID="424242"`
# above. Set it here too so this (parent-shell) path computation matches.
_GH_APP_ID="424242"
poison_cache="$(_github_app_installation_cache_path "$poison_owner")"
mkdir -p "$(dirname "$poison_cache")"
printf '%s' "null" > "$poison_cache"
if heal_token=$(github_app_get_token "${poison_owner}/repo") && [[ "$heal_token" == "ghs_mintedvalue" ]]; then
    cache_after=$(cat "$poison_cache")
    if [[ "$cache_after" == "55" ]]; then
        pass "pre-poisoned 'null' installation cache is treated as a miss and self-heals to the numeric id"
    else
        fail "poisoned cache should be rewritten with the numeric id" "cache now: '${cache_after}'"
    fi
else
    fail "github_app_get_token should self-heal past a poisoned 'null' cache" "got: ${heal_token:-<none>}"
fi

# ============================================================================
# `get-token` CLI envelope carries a non-empty installation_id (#5401
# regression test: `_gh_app_token=$(github_app_get_token "$_nwo")` runs the
# mint in a SUBSHELL, so GITHUB_APP_INSTALLATION_ID's assignment inside it
# never propagated back out -- `installation_id` came back "" even on a
# successful mint).
# ============================================================================
echo "Testing get-token CLI envelope installation_id (#5401)..."

# The stub `curl`/`github_app_jwt` functions above only exist in THIS shell;
# `get-token` runs as a genuine child process (matching how `loom-daemon`
# invokes it), so both the functions AND the plain variables the `curl` stub
# reads (`STUB_INSTALL_BODY`/`STUB_INSTALL_CODE`) must be exported for the
# child to see them.
export STUB_INSTALL_BODY='{"id": 55}'
export STUB_INSTALL_CODE='200'
export -f curl github_app_jwt
cli_get_token_output=$(bash "$LIB_DIR/github-app-token.sh" get-token cliowner/repo)
cli_get_token_status=$(echo "$cli_get_token_output" | jq -r '.status')
cli_get_token_installation_id=$(echo "$cli_get_token_output" | jq -r '.installation_id')
cli_get_token_token=$(echo "$cli_get_token_output" | jq -r '.token')
if [[ "$cli_get_token_status" == "ok" && "$cli_get_token_installation_id" == "55" && "$cli_get_token_token" == "ghs_mintedvalue" ]]; then
    pass "\`get-token\` CLI envelope reports the real installation_id on a successful mint"
else
    fail "\`get-token\` CLI envelope should carry a non-empty, correct installation_id" "$cli_get_token_output"
fi

# ============================================================================
# `scoped-token` narrow issuance (#14716): ONE repository, Contents read,
# the repository ids and permissions the issuer bound PAIRED with the token
# in the envelope. The writer mint (`get-token`) is untouched by this mode.
# ============================================================================
echo "Testing scoped-token narrow issuance (#14716)..."

# The scoped stub answers the access_tokens route with repository-bound
# evidence; a response naming no repository must refuse, never patch up.
# Exported like STUB_INSTALL_BODY: the curl stub runs in the CHILD shell.
export scoped_curl_body='{
    "token": "ghs_scopedvalue",
    "expires_at": "2099-01-01T00:00:00Z",
    "repository_selection": "selected",
    "repositories": [{"id": 907216439, "full_name": "cliowner/repo"}],
    "permissions": {"contents": "read", "metadata": "read"}
}'
curl() {
    local url=""
    printf '%s\n' "$*" >> "$STUB_CURL_ARGV_LOG"
    for _a in "$@"; do url="$_a"; done
    case "$url" in
        */installation) printf '%s\n%s' "$STUB_INSTALL_BODY" "$STUB_INSTALL_CODE" ;;
        */access_tokens) printf '%s\n%s' "$scoped_curl_body" '200' ;;
        *) printf '%s\n%s' '{}' '404' ;;
    esac
}
export -f curl
: > "$STUB_CURL_ARGV_LOG"
if cli_scoped_output=$(bash "$LIB_DIR/github-app-token.sh" scoped-token cliowner/repo) && \
    jq -e '. == {
        status:"ok", token:"ghs_scopedvalue", installation_id:"55", app_id:"424242",
        expires_at:"2099-01-01T00:00:00Z", repository_ids:[907216439],
        permissions:{contents:"read", metadata:"read"}
    }' <<< "$cli_scoped_output" >/dev/null; then
    pass "\`scoped-token\` pairs the credential and issuer evidence from a multiline response"
else
    fail "multiline scoped mint should return the complete envelope" "got: $cli_scoped_output"
fi
if [[ -s "$STUB_CURL_ARGV_LOG" ]] && ! grep -q 'Authorization:\|fake\.jwt' "$STUB_CURL_ARGV_LOG"; then
    pass "scoped mint keeps credentials off curl's argv (#10463)"
else
    fail "the scoped mint must not put Authorization or the JWT on argv" "$(cat "$STUB_CURL_ARGV_LOG")"
fi

# The narrow request must name the BARE repository (GitHub's `repositories`
# contract), never `owner/repo` (#14726).
if grep -q '"repositories":\["repo"\]' "$STUB_CURL_ARGV_LOG" \
    && ! grep -q '"repositories":\["cliowner/repo"\]' "$STUB_CURL_ARGV_LOG"; then
    pass "scoped mint request names the bare repository, not owner/repo (#14726)"
else
    fail "the scoped mint request must send repositories:[\"repo\"]" "$(cat "$STUB_CURL_ARGV_LOG")"
fi

# The verifier decides Contents read from the issuer's answer, even if it
# differs from the requested permissions.
scoped_curl_body=$(jq -c 'del(.permissions.contents)' <<< "$scoped_curl_body")
cli_scoped_output=$(bash "$LIB_DIR/github-app-token.sh" scoped-token cliowner/repo)
if jq -e '.status == "ok" and .permissions == {"metadata":"read"}' <<< "$cli_scoped_output" >/dev/null; then
    pass "metadata-only scoped mint carries only the granted permission"
else
    fail "metadata-only scoped mint reported the wrong permissions" "$cli_scoped_output"
fi

scoped_curl_body=$(jq -c 'del(.permissions)' <<< "$scoped_curl_body")
cli_scoped_output=$(bash "$LIB_DIR/github-app-token.sh" scoped-token cliowner/repo)
if jq -e '.status == "ok" and .permissions == {}' <<< "$cli_scoped_output" >/dev/null; then
    pass "scoped mint with omitted permissions carries an empty permission map"
else
    fail "missing permissions must supply no scope evidence" "$cli_scoped_output"
fi

# A scoped mint whose response names no repository is refused.
scoped_curl_body='{"token":"ghs_scopedvalue","expires_at":"2099-01-01T00:00:00Z"}'
cli_scoped_bad=$(bash "$LIB_DIR/github-app-token.sh" scoped-token cliowner/repo)
if [[ "$(echo "$cli_scoped_bad" | jq -r '.status')" == "error" ]]; then
    pass "\`scoped-token\` refuses a mint response with no repository ids"
else
    fail "a repository-less scoped mint must be an error envelope" "$cli_scoped_bad"
fi
# A scoped mint whose response names no token is refused.
scoped_curl_body='{"expires_at":"2099-01-01T00:00:00Z","repositories":[{"id":1}]}'
cli_scoped_notok=$(bash "$LIB_DIR/github-app-token.sh" scoped-token cliowner/repo)
if [[ "$(echo "$cli_scoped_notok" | jq -r '.status')" == "error" ]]; then
    pass "\`scoped-token\` refuses a mint response with no token"
else
    fail "a token-less scoped mint must be an error envelope" "$cli_scoped_notok"
fi

# ============================================================================
# A FAILED mint must carry its reason out of the subshell (#14680 review of
# #14726): both CLI envelopes used to report status:"error" with an EMPTY
# message — the mint failed inside a nested `$( )`, `_GH_APP_LAST_ERROR` died
# in that inner subshell, and the envelope read the parent's empty value.
# ============================================================================
echo "Testing failed-mint error text survives the CLI envelope (#14680)..."

export STUB_INSTALL_BODY='{"id": 55}'
export STUB_INSTALL_CODE='200'
export scoped_curl_body='{"token":"ghs_scopedvalue","expires_at":"2099-01-01T00:00:00Z","repositories":[{"id":907216439}],"permissions":{"contents":"read"}}'
export scoped_curl_code='200'
export LOOM_GITHUB_APP_ID="424242"
export LOOM_GITHUB_APP_KEY_PATH="$KEY_PATH"
curl() {
    local url=""
    for _a in "$@"; do url="$_a"; done
    case "$url" in
        */installation) printf '%s\n%s' "$STUB_INSTALL_BODY" "$STUB_INSTALL_CODE" ;;
        */access_tokens) printf '%s\n%s' "$scoped_curl_body" "$scoped_curl_code" ;;
        *) printf '%s\n%s' '{}' '404' ;;
    esac
}
github_app_jwt() { echo "fake.jwt.signature"; }
export -f curl github_app_jwt

# A scoped mint the API refuses (403): the envelope must carry the helper's
# own reason, not an empty message.
scoped_curl_code='403'
export LOOM_GITHUB_APP_CACHE_DIR="$WORK_DIR/cache-errtext-scoped"
cli_scoped_refused=$(bash "$LIB_DIR/github-app-token.sh" scoped-token cliowner/repo)
cli_scoped_message=$(echo "$cli_scoped_refused" | jq -r '.message')
if [[ "$(echo "$cli_scoped_refused" | jq -r '.status')" == "error" \
    && "$cli_scoped_message" == *403* && "$cli_scoped_message" == *scoped* ]]; then
    pass "\`scoped-token\` error envelope carries the failed mint's reason"
else
    fail "a refused scoped mint must report a non-empty reason" "$cli_scoped_refused"
fi

# A writer mint the API refuses (403): same rule for \`get-token\`.
export LOOM_GITHUB_APP_CACHE_DIR="$WORK_DIR/cache-errtext-writer"
cli_writer_refused=$(bash "$LIB_DIR/github-app-token.sh" get-token cliowner/repo)
cli_writer_message=$(echo "$cli_writer_refused" | jq -r '.message')
if [[ "$(echo "$cli_writer_refused" | jq -r '.status')" == "error" \
    && "$cli_writer_message" == *403* && "$cli_writer_message" == *installation* ]]; then
    pass "\`get-token\` error envelope carries the failed mint's reason"
else
    fail "a refused writer mint must report a non-empty reason" "$cli_writer_refused"
fi

# An installation the API cannot resolve (404): the scoped envelope names it.
scoped_curl_code='200'
STUB_INSTALL_CODE='404'
export LOOM_GITHUB_APP_CACHE_DIR="$WORK_DIR/cache-errtext-install"
cli_install_refused=$(bash "$LIB_DIR/github-app-token.sh" scoped-token cliowner/repo)
cli_install_message=$(echo "$cli_install_refused" | jq -r '.message')
if [[ "$(echo "$cli_install_refused" | jq -r '.status')" == "error" \
    && "$cli_install_message" == *installation* && -n "$cli_install_message" ]]; then
    pass "\`scoped-token\` error envelope carries a failed installation resolve"
else
    fail "a failed installation resolve must report a non-empty reason" "$cli_install_refused"
fi

unset scoped_curl_code
STUB_INSTALL_CODE='200'
unset -f curl github_app_jwt
unset LOOM_GITHUB_APP_ID LOOM_GITHUB_APP_KEY_PATH
export LOOM_GITHUB_APP_CACHE_DIR="$WORK_DIR/cache"

# ============================================================================
# Installation cache is keyed by (owner, app id), not owner alone (#5912): two
# different GitHub Apps configured under the same owner must not collide on
# one cache file, regardless of which resolves first.
# ============================================================================
echo "Testing installation cache keying by (owner, app id) (#5912)..."

shared_owner="shared-owner"

_GH_APP_ID="111111"
path_app_one="$(_github_app_installation_cache_path "$shared_owner")"
_GH_APP_ID="222222"
path_app_two="$(_github_app_installation_cache_path "$shared_owner")"
_GH_APP_ID=""

if [[ "$path_app_one" != "$path_app_two" ]]; then
    pass "two different app ids for the same owner resolve to distinct cache paths"
else
    fail "cache paths should differ by app id" "both resolved to: $path_app_one"
fi

# End-to-end: mint via app 111111 (installation 55), then via app 222222
# (installation 66) for the same owner/repo -- each must resolve/cache its
# own installation id without clobbering the other, in either order. Redefine
# the network/JWT stubs -- the #5401 section above `unset -f`'d them, and
# `get-token` runs as a genuine child process so both the functions and the
# `STUB_INSTALL_*` variables they read must be exported for the child to see.
curl() {
    local url=""
    for _a in "$@"; do url="$_a"; done
    case "$url" in
        */installation) printf '%s\n%s' "$STUB_INSTALL_BODY" "$STUB_INSTALL_CODE" ;;
        */access_tokens) printf '%s\n%s' '{"token":"ghs_mintedvalue","expires_at":"2099-01-01T00:00:00Z"}' '200' ;;
        *) printf '%s\n%s' '{}' '404' ;;
    esac
}
github_app_jwt() { echo "fake.jwt.signature"; }
export LOOM_GITHUB_APP_KEY_PATH="$KEY_PATH"
export -f curl github_app_jwt

export STUB_INSTALL_BODY='{"id": 55}'
export STUB_INSTALL_CODE='200'
app_one_out=$(LOOM_GITHUB_APP_ID="111111" bash "$LIB_DIR/github-app-token.sh" get-token "${shared_owner}/repo")
app_one_installation_id=$(echo "$app_one_out" | jq -r '.installation_id')

export STUB_INSTALL_BODY='{"id": 66}'
app_two_out=$(LOOM_GITHUB_APP_ID="222222" bash "$LIB_DIR/github-app-token.sh" get-token "${shared_owner}/repo")
app_two_installation_id=$(echo "$app_two_out" | jq -r '.installation_id')

# Re-resolve app one again (no re-stub needed -- it should hit its own cache
# file, still holding installation 55, not app two's 66).
app_one_out_again=$(LOOM_GITHUB_APP_ID="111111" bash "$LIB_DIR/github-app-token.sh" get-token "${shared_owner}/repo")
app_one_installation_id_again=$(echo "$app_one_out_again" | jq -r '.installation_id')

if [[ "$app_one_installation_id" == "55" && "$app_two_installation_id" == "66" \
      && "$app_one_installation_id_again" == "55" ]]; then
    pass "two apps sharing an owner resolve/cache independent installation ids without clobbering each other"
else
    fail "app-scoped installation caches should not collide" \
      "app_one=$app_one_installation_id app_two=$app_two_installation_id app_one_again=$app_one_installation_id_again"
fi

unset -f curl github_app_jwt
unset LOOM_GITHUB_APP_ID LOOM_GITHUB_APP_KEY_PATH STUB_INSTALL_BODY STUB_INSTALL_CODE

# ============================================================================
# Per-owner writer selection (forge.identities.writers[], #12446)
# ============================================================================
echo "Testing per-owner writer selection..."

WRITERS_REPO="$WORK_DIR/writers-repo"
mkdir -p "$WRITERS_REPO/.loom"
cat > "$WRITERS_REPO/.loom/config.json" <<CFG
{"forge":{"githubApp":{"appId":"100","privateKeyPath":"$KEY_PATH"},
  "identities":{"writers":[
    {"appId":"200","privateKeyPath":"$KEY_PATH","owners":["OrgTwo","org-three"]},
    {"appId":"300","privateKeyPath":"$KEY_PATH","owners":["orgtwo"]}]}}}
CFG
unset LOOM_GITHUB_APP_ID LOOM_GITHUB_APP_KEY_PATH 2>/dev/null || true

resolved_app_for() {
    REPO_ROOT="$WRITERS_REPO" LOOM_CONFIG_DEFAULTS_FILE="" bash -c "
        source '$LIB_DIR/github-app-token.sh'
        github_app_configured '$1' && printf '%s' \"\$_GH_APP_ID\"
      "
}

if [[ "$(resolved_app_for orgtwo)" == "200" && "$(resolved_app_for ORG-THREE)" == "200" ]]; then
    pass "a listed owner resolves its writer app (case-insensitive, first match wins)"
else
    fail "listed owner should resolve writers[0]" "orgtwo=$(resolved_app_for orgtwo) org-three=$(resolved_app_for ORG-THREE)"
fi
if [[ "$(resolved_app_for someone-else)" == "100" && "$(resolved_app_for '')" == "100" ]]; then
    pass "an unlisted owner (or none) falls back to forge.githubApp"
else
    fail "unlisted owner should fall back to forge.githubApp"
fi
if [[ "$(LOOM_GITHUB_APP_ID=999 LOOM_GITHUB_APP_KEY_PATH="$KEY_PATH" resolved_app_for orgtwo)" == "999" ]]; then
    pass "env LOOM_GITHUB_APP_ID still beats a per-owner writer"
else
    fail "env override should beat writers[]"
fi

# The shell filter must agree with `forge_identity::writer_for_owner` on
# malformed entries (Rust drops one bad element / skips one bad entry; it never
# turns the whole `writers[]` off).
WRITERS_REPO_ORIG="$WRITERS_REPO"
WRITERS_REPO="$WORK_DIR/writers-repo-edge"
mkdir -p "$WRITERS_REPO/.loom"
cat > "$WRITERS_REPO/.loom/config.json" <<CFG
{"forge":{"githubApp":{"appId":"100","privateKeyPath":"$KEY_PATH"},
  "identities":{"writers":[
    {"appId":"  ","privateKeyPath":"$KEY_PATH","owners":["emptyid"]},
    {"appId":"400","privateKeyPath":"   ","owners":["emptykey"]},
    {"appId":"500","privateKeyPath":"$KEY_PATH","owners":[7,null," Spaced ","mixed","bad_name","-lead"]},
    {"appId":600,"privateKeyPath":"$KEY_PATH","owners":["emptyid","emptykey","numid"]}]}}}
CFG
if [[ "$(resolved_app_for spaced)" == "500" && "$(resolved_app_for mixed)" == "500" ]]; then
    pass "a non-string owners element is dropped alone; surrounding whitespace is trimmed"
else
    fail "bad owners element must not hide the list" "spaced=$(resolved_app_for spaced) mixed=$(resolved_app_for mixed)"
fi
if [[ "$(resolved_app_for emptyid)" == "600" && "$(resolved_app_for emptykey)" == "600" && "$(resolved_app_for numid)" == "600" ]]; then
    pass "an entry with an empty appId / privateKeyPath is skipped; numeric appId accepted"
else
    fail "invalid entries should be skipped" "emptyid=$(resolved_app_for emptyid) emptykey=$(resolved_app_for emptykey) numid=$(resolved_app_for numid)"
fi
if [[ "$(resolved_app_for bad_name)" == "100" && "$(resolved_app_for -lead)" == "100" ]]; then
    pass "an owner that is not a valid GitHub login is dropped, as valid_owner drops it"
else
    fail "invalid owner names should not match a writer" "bad_name=$(resolved_app_for bad_name) -lead=$(resolved_app_for -lead)"
fi
WRITERS_REPO="$WRITERS_REPO_ORIG"

# Two owners mint with two different app ids through the CLI envelope.
export LOOM_GITHUB_APP_CACHE_DIR="$WORK_DIR/cache-writers"
curl() {
    local url="" arg
    for arg in "$@"; do [[ "$arg" == https://* ]] && url="$arg"; done
    if [[ "$url" == */installation ]]; then
        printf '{"id": 77}\n200'
    else
        printf '{"token":"ghs_stub","expires_at":"2099-01-01T00:00:00Z"}\n201'
    fi
}
export -f curl
listed_out=$(REPO_ROOT="$WRITERS_REPO" LOOM_CONFIG_DEFAULTS_FILE="" bash "$LIB_DIR/github-app-token.sh" get-token "orgtwo/repo")
other_out=$(REPO_ROOT="$WRITERS_REPO" LOOM_CONFIG_DEFAULTS_FILE="" bash "$LIB_DIR/github-app-token.sh" get-token "someone-else/repo")
if [[ "$(echo "$listed_out" | jq -r '.app_id')" == "200" && "$(echo "$other_out" | jq -r '.app_id')" == "100" ]]; then
    pass "get-token mints with a different app id per owner"
else
    fail "get-token should report per-owner app ids" "listed=$listed_out other=$other_out"
fi
unset -f curl

# ============================================================================
# forge.githubApp.{appId,privateKeyPath} come from the config
# _github_app_load_config already resolved (#15895). They used to go back
# through the resolver's dotted-path getter, which merges the tier chain once
# more per key and, when jq failed inside it, left the status non-zero but
# $_GH_APP_LAST_ERROR empty -- the CLI envelope said "error" with no message.
# ============================================================================
echo "Testing forge.githubApp is read from the resolved config, once (#15895)..."

unset LOOM_GITHUB_APP_ID LOOM_GITHUB_APP_KEY_PATH 2>/dev/null || true
REAL_JQ="$(command -v jq)"

# cfg_repo <name> <json> -> a non-git fixture root whose legacy tier
# (.loom/config.json) is <json>.
cfg_repo() {
    local root="$WORK_DIR/15895-$1"
    mkdir -p "$root/.loom"
    printf '%s\n' "$2" > "$root/.loom/config.json"
    echo "$root"
}

# cfg_probe <root> [owner] -> sources the library in a child with CFG_JQ_DIR
# (a stub jq, when set) first on PATH and REPO_ROOT=<root>, calls
# github_app_configured in an `|| rc=$?` context (the shape of every
# production caller) and reports on stdout, one "[<value>]" field per line:
# rc / id / key / last_error. Pass the App env vars to override config.
cfg_probe() {
    local root="$1" owner="${2:-}"
    PATH="${CFG_JQ_DIR:+$CFG_JQ_DIR:}$PATH" REPO_ROOT="$root" LOOM_CONFIG_DEFAULTS_FILE="" \
      LOOM_GITHUB_APP_ID="${LOOM_GITHUB_APP_ID-}" LOOM_GITHUB_APP_KEY_PATH="${LOOM_GITHUB_APP_KEY_PATH-}" \
      bash -c '
        source "$1"
        rc=0
        github_app_configured "$2" || rc=$?
        printf "rc=[%s]\nid=[%s]\nkey=[%s]\nlast_error=[%s]\n" \
          "$rc" "$_GH_APP_ID" "$_GH_APP_KEY_PATH" "${_GH_APP_LAST_ERROR:-}"
      ' _ "$LIB_DIR/github-app-token.sh" "$owner" 2>/dev/null
}

# cfg_field <rc|id|key|last_error> <probe output> -> that field's value.
cfg_field() {
    sed -n "s/^$1=\[\(.*\)\]$/\1/p" <<<"$2"
}

RESOLVED_REPO="$(cfg_repo resolved "{\"forge\":{\"githubApp\":{\"appId\":\"99999\",\"privateKeyPath\":\"$KEY_PATH\"}}}")"

# The read matches the resolver's dotted-path getter: a scalar is stringified
# (a numeric appId), null reads as absent, and a missing key leaves the
# "not configured" statuses -- 1, the fallback -- exactly as before.
probe_out="$(cfg_probe "$RESOLVED_REPO")"
if [[ "$(cfg_field rc "$probe_out")" == 0 && "$(cfg_field id "$probe_out")" == "99999" \
      && "$(cfg_field key "$probe_out")" == "$KEY_PATH" ]]; then
    pass "forge.githubApp is read from the resolved config (strings)"
else
    fail "forge.githubApp strings should resolve from the resolved config" "$probe_out"
fi

NUMERIC_REPO="$(cfg_repo numeric "{\"forge\":{\"githubApp\":{\"appId\":99999,\"privateKeyPath\":\"$KEY_PATH\"}}}")"
probe_out="$(cfg_probe "$NUMERIC_REPO")"
if [[ "$(cfg_field rc "$probe_out")" == 0 && "$(cfg_field id "$probe_out")" == "99999" ]]; then
    pass "a numeric forge.githubApp.appId is stringified, as the getter prints it"
else
    fail "a numeric appId should read as its string form" "$probe_out"
fi

NULL_REPO="$(cfg_repo null "{\"forge\":{\"githubApp\":{\"appId\":null,\"privateKeyPath\":\"$KEY_PATH\"}}}")"
probe_out="$(cfg_probe "$NULL_REPO")"
if [[ "$(cfg_field rc "$probe_out")" == 1 && -z "$(cfg_field id "$probe_out")" \
      && "$(cfg_field last_error "$probe_out")" == *"github app not configured"* ]]; then
    pass "a null forge.githubApp.appId reads as absent -> not configured (status 1)"
else
    fail "a null appId should read as absent and report not configured" "$probe_out"
fi

SCALAR_REPO="$(cfg_repo scalar '{"forge":"not-an-object"}')"
probe_out="$(cfg_probe "$SCALAR_REPO")"
if [[ "$(cfg_field rc "$probe_out")" == 1 && "$(cfg_field last_error "$probe_out")" == *"github app not configured"* ]]; then
    pass "a path through a non-object reads as absent, not as a failure"
else
    fail "a non-object forge should read as absent and report not configured" "$probe_out"
fi

NOKEY_REPO="$(cfg_repo nokey '{"forge":{"githubApp":{"appId":"99999"}}}')"
probe_out="$(cfg_probe "$NOKEY_REPO")"
if [[ "$(cfg_field rc "$probe_out")" == 1 && "$(cfg_field last_error "$probe_out")" == *"private key path not configured"* ]]; then
    pass "an absent forge.githubApp.privateKeyPath keeps the existing not-configured error"
else
    fail "a missing privateKeyPath should report the existing not-configured error" "$probe_out"
fi

# One resolve serves the whole call. This stub records each of the resolver's
# final merges; the getter used to add one per key still missing after the
# writer lookup, for an unlisted owner too.
COUNT_BIN="$WORK_DIR/15895-count-bin"
mkdir -p "$COUNT_BIN"
cat >"$COUNT_BIN/jq" <<'STUB'
#!/usr/bin/env bash
# Pass-through jq that records each of the resolver's final merges.
for arg in "$@"; do
  case "$arg" in
    'reduce .[] as $t'*) echo merge >>"$MERGE_LOG" ;;
  esac
done
exec "$REAL_JQ" "$@"
STUB
chmod +x "$COUNT_BIN/jq"
export REAL_JQ MERGE_LOG="$WORK_DIR/15895-merge.log"

count_merges() {
    : >"$MERGE_LOG"
    CFG_JQ_DIR="$COUNT_BIN" cfg_probe "$@" >/dev/null
    grep -c . "$MERGE_LOG" || true
}

for count_case in "" "someone-else"; do
    merges="$(count_merges "$RESOLVED_REPO" "$count_case")"
    if [[ "$merges" -eq 1 ]]; then
        pass "one config resolve per call, owner='${count_case}' (the keys add none)"
    else
        fail "forge.githubApp must not be re-resolved per key, owner='${count_case}'" "merges=$merges, want 1"
    fi
done
merges="$(LOOM_GITHUB_APP_ID=11111 LOOM_GITHUB_APP_KEY_PATH="$KEY_PATH" count_merges "$RESOLVED_REPO")"
if [[ "$merges" -eq 0 ]]; then
    pass "env-supplied id/key still short-circuit the config read (no resolve)"
else
    fail "env-supplied id/key should resolve no config" "merges=$merges, want 0"
fi

# A jq that lets the up-front resolve complete and refuses every later call
# (exit $REFUSE_RC): the shape of the issue's probe, where the read failed
# with a reason nobody set. The stub runs the resolver's final merge against
# the real jq, then refuses each later call -- except the CLI's own envelope
# emitters, whose program starts with "{status", so an envelope can still be
# asserted.
REFUSE_BIN="$WORK_DIR/15895-refuse-bin"
mkdir -p "$REFUSE_BIN"
cat >"$REFUSE_BIN/jq" <<'STUB'
#!/usr/bin/env bash
if [[ -s "$REFUSE_STATE" && "${@: -1}" != '{status'* ]]; then
  echo "stub jq: call after the resolve refused" >&2
  exit "${REFUSE_RC:-126}"
fi
for arg in "$@"; do
  case "$arg" in
    'reduce .[] as $t'*) echo resolved >"$REFUSE_STATE" ;;
  esac
done
exec "$REAL_JQ" "$@"
STUB
chmod +x "$REFUSE_BIN/jq"
export REFUSE_STATE="$WORK_DIR/15895-refuse-state" REFUSE_RC=126

# refuse_case <owner> <key the reason must name> [env app id] -> a refused
# read must come back non-zero, never 1 (the fallback status), with a
# non-empty $_GH_APP_LAST_ERROR naming the key and the root.
refuse_case() {
    local owner="$1" key="$2" env_id="${3:-}" probe_out probe_rc probe_err
    : >"$REFUSE_STATE"
    probe_out="$(CFG_JQ_DIR="$REFUSE_BIN" LOOM_GITHUB_APP_ID="$env_id" cfg_probe "$RESOLVED_REPO" "$owner")"
    probe_rc="$(cfg_field rc "$probe_out")"
    probe_err="$(cfg_field last_error "$probe_out")"
    if [[ -n "$probe_rc" && "$probe_rc" -ne 0 && "$probe_rc" -ne 1 && -n "$probe_err" \
          && "$probe_err" == *"forge.githubApp.$key"* && "$probe_err" == *"$RESOLVED_REPO"* ]]; then
        pass "a jq refusing after the resolve (exit $REFUSE_RC): non-zero, not 1, reason names forge.githubApp.$key (owner='$owner', env id='${env_id:-none}')"
    else
        fail "a failed forge.githubApp.$key read must set a reason and never return 1 (owner='$owner', env id='${env_id:-none}')" "$probe_out"
    fi
}
refuse_case "" appId
refuse_case acme appId
# Only the key path is read when the env supplies the id: the reason must
# name that read, not the one that was skipped.
refuse_case "" privateKeyPath 11111
# jq itself never exits 1 (that takes -e) but a wrapper can. Status 1 is
# "not configured" to every caller -- the ambient-auth fallback (#15873) --
# so a failed read must not arrive as 1 whatever jq returned.
REFUSE_RC=1
refuse_case "" appId

# The same failure through the CLI: the envelope must carry the reason
# instead of the empty message the issue observed -- and for a jq that exits
# 1 it must still say "error", never "not_configured".
# cli_refused <label> <cli args...> -> runs the CLI under the refusing jq.
cli_refused() {
    local label="$1" cli_out
    shift
    : >"$REFUSE_STATE"
    cli_out=$(PATH="$REFUSE_BIN:$PATH" REPO_ROOT="$RESOLVED_REPO" LOOM_CONFIG_DEFAULTS_FILE="" \
      LOOM_GITHUB_APP_ID='' LOOM_GITHUB_APP_KEY_PATH='' \
      bash "$LIB_DIR/github-app-token.sh" "$@" 2>/dev/null)
    if [[ "$(jq -r '.status' <<<"$cli_out")" == "error" \
          && "$(jq -r '.message' <<<"$cli_out")" == *"forge.githubApp.appId"* ]]; then
        pass "\`$label\` envelope carries the failed read's reason (jq exit $REFUSE_RC)"
    else
        fail "a failed forge.githubApp read (jq exit $REFUSE_RC) must report error with its reason, never not_configured" "$cli_out"
    fi
}
for REFUSE_RC in 126 1; do
    cli_refused status status
    cli_refused "get-token acme/repo" get-token acme/repo
done

# The resolve itself failing with status 1 (#16021). Real jq never exits 1
# without -e, but a wrapper or shim can, and the resolve site used to hand
# that status straight through: github_app_configured returned 1 -- "not
# configured", the ambient-auth fallback -- for a config it could not read,
# and the CLI envelope said "not_configured" with a resolve-failure message.
# This stub refuses ONLY the resolver's final merge (exit $MERGE_RC); every
# other call -- the tier reads, the key reads, the CLI's envelope emitters --
# goes to the real jq.
MERGE_BIN="$WORK_DIR/16021-merge-bin"
mkdir -p "$MERGE_BIN"
cat >"$MERGE_BIN/jq" <<'STUB'
#!/usr/bin/env bash
for arg in "$@"; do
  case "$arg" in
    'reduce .[] as $t'*) echo "stub jq: the resolver's merge refused" >&2; exit "${MERGE_RC:-1}" ;;
  esac
done
exec "$REAL_JQ" "$@"
STUB
chmod +x "$MERGE_BIN/jq"
export MERGE_RC=1

# resolve_refused_case <owner> -> github_app_configured under the
# merge-refusing jq: non-zero, never 1 (jq's 1 comes back as 2; any other
# status propagates unchanged), with a non-empty reason naming the failed
# resolve and the root.
resolve_refused_case() {
    local owner="$1" probe_out probe_rc probe_err want_rc="$MERGE_RC"
    [[ "$want_rc" -ne 1 ]] || want_rc=2
    probe_out="$(CFG_JQ_DIR="$MERGE_BIN" cfg_probe "$RESOLVED_REPO" "$owner")"
    probe_rc="$(cfg_field rc "$probe_out")"
    probe_err="$(cfg_field last_error "$probe_out")"
    if [[ "$probe_rc" == "$want_rc" && -n "$probe_err" \
          && "$probe_err" == *"config resolution failed"* && "$probe_err" == *"$RESOLVED_REPO"* ]]; then
        pass "a jq refusing the resolver's merge (exit $MERGE_RC): github_app_configured returns $want_rc, never 1, reason names the failed resolve (owner='$owner')"
    else
        fail "a failed config resolve (jq exit $MERGE_RC) must return $want_rc, never 1, with a reason (owner='$owner')" "$probe_out"
    fi
}
for MERGE_RC in 1 126 3; do
    resolve_refused_case ""
    resolve_refused_case acme
done

# The same failure through the CLI: for a jq that exits 1 on the merge the
# envelope must say "error", never "not_configured" -- the status the daemon
# maps to GithubAppOutcome::NotConfigured, the ambient-auth path.
# cli_merge_refused <label> <cli args...> -> runs the CLI under the
# merge-refusing jq.
cli_merge_refused() {
    local label="$1" cli_out
    shift
    cli_out=$(PATH="$MERGE_BIN:$PATH" REPO_ROOT="$RESOLVED_REPO" LOOM_CONFIG_DEFAULTS_FILE="" \
      LOOM_GITHUB_APP_ID='' LOOM_GITHUB_APP_KEY_PATH='' \
      bash "$LIB_DIR/github-app-token.sh" "$@" 2>/dev/null)
    if [[ "$(jq -r '.status' <<<"$cli_out")" == "error" \
          && "$(jq -r '.message' <<<"$cli_out")" == *"config resolution failed"* ]]; then
        pass "\`$label\` envelope says error for a failed resolve (jq exit $MERGE_RC), never not_configured"
    else
        fail "a failed config resolve (jq exit $MERGE_RC) must report error with its reason, never not_configured" "$cli_out"
    fi
}
for MERGE_RC in 1 126; do
    cli_merge_refused status status
    cli_merge_refused "get-token acme/repo" get-token acme/repo
done

unset REAL_JQ MERGE_LOG REFUSE_STATE REFUSE_RC MERGE_RC

# ============================================================================
# A writer rotation during `get-token` (#17921): the envelope's app_id and
# token must come from ONE selection, or a seat is told the wrong login.
# ============================================================================
echo "Testing get-token keeps app id and token paired across a writer rotation..."

ROTATE_REPO="$WORK_DIR/rotate-repo"
mkdir -p "$ROTATE_REPO/.loom"
export ROTATE_REPO ROTATE_KEY="$KEY_PATH"
rotate_writer() {
    printf '{"forge":{"githubApp":{"appId":"%s","privateKeyPath":"%s"}}}\n' \
        "$1" "$ROTATE_KEY" > "$ROTATE_REPO/.loom/config.json"
}
# The mint answers with a token naming the App whose JWT asked for it.
curl() {
    local url="" cfg="" prev="" jwt payload
    for _a in "$@"; do
        [[ "$prev" != "--config" ]] || cfg="$(cat "$_a")"
        prev="$_a"
        url="$_a"
    done
    case "$url" in
        */installation)
            [[ "$ROTATE_AT" != lookup ]] || rotate_writer 222222
            printf '%s\n%s' '{"id": 77}' '200' ;;
        */access_tokens)
            jwt="${cfg#*Bearer }"
            payload="${jwt#*.}"
            payload="$(printf '%s' "${payload%%.*}" | tr '_-' '/+')"
            while (( ${#payload} % 4 )); do payload+="="; done
            printf '{"token":"ghs_by_%s","expires_at":"2099-01-01T00:00:00Z"}\n200' \
                "$(printf '%s' "$payload" | base64 -d | command jq -r '.iss')" ;;
        *) printf '%s\n%s' '{}' '404' ;;
    esac
}
# `resolved`: rotate right after the CLI's own first resolve has been read.
jq() {
    local rc=0
    command jq "$@" || rc=$?
    if [[ "$ROTATE_AT" == resolved && "$*" == *"forge.githubApp.privateKeyPath"* ]]; then
        rotate_writer 222222
    fi
    return "$rc"
}
export -f curl jq rotate_writer

for ROTATE_AT in resolved lookup; do
    export ROTATE_AT
    rotate_writer 111111
    rm -rf "$LOOM_GITHUB_APP_CACHE_DIR"
    rotate_out=$(REPO_ROOT="$ROTATE_REPO" LOOM_CONFIG_DEFAULTS_FILE="" \
        bash "$LIB_DIR/github-app-token.sh" get-token rotating/repo)
    if command jq -e '.status == "ok" and .token == "ghs_by_" + .app_id' \
        <<<"$rotate_out" >/dev/null; then
        pass "rotation at '$ROTATE_AT': app_id names the App that minted the token"
    else
        fail "rotation at '$ROTATE_AT' split app_id from the token" "$rotate_out"
    fi
done

unset -f curl jq rotate_writer
unset ROTATE_REPO ROTATE_KEY ROTATE_AT

# ============================================================================
# `cached-token` (#17932): the cached token or an error, never a request. The
# stubbed curl records any call; nothing reaches GitHub.
# ============================================================================
echo "Testing cached-token..."

export CURL_LOG="$WORK_DIR/cached-token-curl.log"
curl() {
    echo call >> "$CURL_LOG"
    return 1
}
github_app_jwt() { echo "fake.jwt.signature"; }
export -f curl github_app_jwt

# cached_case <label> <owner> <cached seconds left> <want>
cached_case() {
    local label="$1" owner="$2" left="$3" want="$4" got
    : > "$CURL_LOG"
    _github_app_write_cache 77 ghs_cached "$(jq -rn --argjson s "$left" 'now + $s | floor | todate')"
    got=$(LOOM_GITHUB_APP_ID=424242 LOOM_GITHUB_APP_KEY_PATH="$KEY_PATH" \
        bash "$LIB_DIR/github-app-token.sh" cached-token "$owner/repo" | jq -r '.token // .status')
    if [[ "$got" == "$want" && ! -s "$CURL_LOG" ]]; then
        pass "$label"
    else
        fail "$label" "want $want and no request, got $got"
    fi
}
printf '77' > "$(_GH_APP_ID=424242 _github_app_installation_cache_path cachedowner)"
cached_case "cached-token returns the valid cached token" cachedowner 1200 ghs_cached
cached_case "cached-token never replaces a token near its end" cachedowner 599 error
cached_case "cached-token never looks up an unknown installation" coldowner 1200 error

unset -f curl github_app_jwt cached_case
unset CURL_LOG

# ============================================================================
# The installation token reaches jq on stdin, never as an argument (#17969):
# the jq sibling of the curl argv fix (#10463). The cache writer and the
# get-token / cached-token success envelope used to pass it as `--arg token`,
# where `ps` and /proc/<pid>/cmdline can read it. A jq wrapper on PATH
# records every argument of every invocation, child shells included.
# ============================================================================
echo "Testing the token stays off jq argv (#17969)..."

# argv_cli <out-file> <cli args...> -> runs the CLI as a child with the
# recording jq on PATH, the curl stub logging every request and a fresh
# recording; ARGV_INV then holds one line per jq invocation: "token" when
# any of its arguments holds the probe token, else "clean", then the program.
ARGV_JQ_REAL="$(type -P jq)"
export ARGV_JQ_REAL ARGV_JQ_LOG="$WORK_DIR/argv-jq.log" ARGV_CURL_LOG="$WORK_DIR/argv-curl.log"
export ARGV_TOKEN="ghs_argvprobe17969synthetic"
export ARGV_INSTALL_BODY='{"id": 55}'
export ARGV_MINT_BODY='{"token":"ghs_argvprobe17969synthetic","expires_at":"2099-01-01T00:00:00Z"}'
ARGV_BIN="$WORK_DIR/argv-bin"
mkdir -p "$ARGV_BIN"
cat > "$ARGV_BIN/jq" <<'STUB'
#!/usr/bin/env bash
{
  printf 'BEGIN\n'
  printf 'ARG:%s\n' "$@"
} >> "$ARGV_JQ_LOG"
exec "$ARGV_JQ_REAL" "$@"
STUB
chmod +x "$ARGV_BIN/jq"
curl() {
    local url=""
    echo call >> "$ARGV_CURL_LOG"
    for _a in "$@"; do url="$_a"; done
    case "$url" in
        */installation) printf '%s\n%s' "$ARGV_INSTALL_BODY" '200' ;;
        */access_tokens) printf '%s\n%s' "$ARGV_MINT_BODY" '200' ;;
        *) printf '%s\n%s' '{}' '404' ;;
    esac
}
github_app_jwt() { echo "fake.jwt.signature"; }
export -f curl github_app_jwt
export LOOM_GITHUB_APP_CACHE_DIR="$WORK_DIR/cache-argv"

argv_cli() {
    local out="$1"
    shift
    : > "$ARGV_JQ_LOG"
    : > "$ARGV_CURL_LOG"
    PATH="$ARGV_BIN:$PATH" LOOM_GITHUB_APP_ID=424242 LOOM_GITHUB_APP_KEY_PATH="$KEY_PATH" \
        bash "$LIB_DIR/github-app-token.sh" "$@" > "$out"
    ARGV_INV="$(awk -v tok="$ARGV_TOKEN" '
        $0 == "BEGIN" { if (n++) print (dirty ? "token " : "clean ") prog; dirty = 0; prog = ""; next }
        { dirty = dirty || index($0, tok); prog = substr($0, 5) }
        END { if (n) print (dirty ? "token " : "clean ") prog }' "$ARGV_JQ_LOG")"
}

# argv_assert <label> [program-prefix] -> from the last recording: at least
# one invocation (of that jq program, when one is named) and no argument of
# those invocations carries the token. A leak names the programs that got it.
argv_assert() {
    local label="$1" prefix="${2:-}" inv leaks
    inv="$ARGV_INV"
    if [[ -n "$prefix" ]]; then
        inv="$(grep -e "^clean $prefix" -e "^token $prefix" <<< "$ARGV_INV" || true)"
    fi
    leaks="$(sed -n 's/^token //p' <<< "$inv" | paste -sd '|' -)"
    if [[ -n "$inv" && -z "$leaks" ]]; then
        pass "$label: no jq argument carries the token ($(grep -c . <<< "$inv") invocation(s) inspected)"
    else
        fail "$label: the token reached jq's argv" "leaking programs: ${leaks:-none}; invocations: $(grep -c . <<< "$inv")"
    fi
}

# argv_envelope <label> <cli stdout> -> one JSON line equal to the fixture.
argv_envelope() {
    local label="$1" out="$2"
    if [[ "$out" != *$'\n'* ]] && jq -e '
        . == {status:"ok", token: env.ARGV_TOKEN, installation_id:"55",
              app_id:"424242", expires_at:"2099-01-01T00:00:00Z"}' <<< "$out" >/dev/null; then
        pass "$label: one JSON line, envelope unchanged"
    else
        fail "$label: the success envelope changed or is not one line" "$out"
    fi
}

# A forced mint: the cache write and the response, with the same token. Each
# is asserted on its own so a regression in one names only that path.
argv_cli "$WORK_DIR/argv-force.out" get-token --force argvowner/repo
argv_assert "get-token --force, every jq call"
argv_assert "get-token --force, cache write" '{token:'
argv_assert "get-token --force, response" '{status:"ok"'
argv_envelope "get-token --force" "$(cat "$WORK_DIR/argv-force.out")"

argv_cache_file="$(_github_app_cache_path 55)"
if [[ -s "$ARGV_CURL_LOG" ]] \
    && jq -e '. == {token: env.ARGV_TOKEN, expires_at:"2099-01-01T00:00:00Z", installation_id:"55"}' \
        "$argv_cache_file" >/dev/null; then
    argv_perms=$(stat -c '%a' "$argv_cache_file" 2>/dev/null || stat -f '%Lp' "$argv_cache_file" 2>/dev/null)
    if [[ "$argv_perms" == 600 ]] && ! compgen -G "$argv_cache_file.tmp.*" >/dev/null; then
        pass "the cache keeps the exact token, installation_id and expires_at at 0600, no temp file left"
    else
        fail "the cache file must be 0600 with its temp file renamed over it" "perms=$argv_perms tmp=$(compgen -G "$argv_cache_file.tmp.*" | tr '\n' ' ')"
    fi
else
    fail "the cache must hold the minted token, installation_id and expires_at" "$(cat "$argv_cache_file" 2>&1)"
fi

# Both cache hits: no request, the same token back, still in no argument.
argv_cli "$WORK_DIR/argv-reuse.out" get-token argvowner/repo
argv_assert "get-token cache hit, every jq call"
argv_assert "get-token cache hit, response" '{status:"ok"'
argv_envelope "get-token cache hit" "$(cat "$WORK_DIR/argv-reuse.out")"
if [[ ! -s "$ARGV_CURL_LOG" ]]; then
    pass "get-token reuses the cached token without an API request"
else
    fail "a fresh cached token must be reused without a request" "$(cat "$ARGV_CURL_LOG")"
fi

argv_cli "$WORK_DIR/argv-cached.out" cached-token argvowner/repo
argv_assert "cached-token, every jq call"
argv_assert "cached-token, response" '{status:"ok"'
argv_envelope "cached-token" "$(cat "$WORK_DIR/argv-cached.out")"

if [[ ! -s "$ARGV_CURL_LOG" ]]; then
    pass "cached-token makes no API request"
else
    fail "cached-token must not reach the API" "$(cat "$ARGV_CURL_LOG")"
fi

unset -f curl github_app_jwt argv_cli argv_assert argv_envelope
unset ARGV_JQ_REAL ARGV_JQ_LOG ARGV_CURL_LOG ARGV_TOKEN ARGV_INSTALL_BODY ARGV_MINT_BODY ARGV_INV

# --- Summary ---
echo ""
echo "────────────────────────────────"
echo "Results: $TESTS_PASSED/$TESTS_RUN passed, $TESTS_FAILED failed"

if [[ $TESTS_FAILED -gt 0 ]]; then
    exit 1
fi
exit 0
