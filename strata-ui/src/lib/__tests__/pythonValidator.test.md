# Python Validator Tests

Unit and integration tests for `pythonValidator.ts` are implemented in
`pythonValidator.test.ts` and executed automatically by Vitest:

```bash
pnpm --filter @strata/ui test
```

## Covered Scenarios

- Valid `strata_fdtd` v0.2 syntax (`from strata_fdtd import ...` and `import strata_fdtd`)
- Default builder template (`getDefaultScript()`) validation
- Backward-compatible deprecation warnings for legacy `metamaterial` / `Scene` snippets
- Missing `strata_fdtd` import detection (without false positives on comments)
- `FDTDSolver(grid=grid)` variable definition ordering checks
- Python syntax error reporting with line numbers via Skulpt `Sk.parse` + `Sk.astFromParse`
- Semantic checks for grid `shape`, `resolution` / `base_resolution`, `PML(depth=...)`, and `GaussianPulse(frequency=...)`
- End-to-end validation and `scriptParser` verification across all bundled `strata-web/public/examples/*.py` scripts
