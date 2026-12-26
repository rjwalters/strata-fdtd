/**
 * Python script validation using Skulpt parser
 *
 * Validates Python syntax and provides helpful error messages
 * for use in the Monaco editor with strata_fdtd v0.2 scripts.
 */

/// <reference path="./skulpt.d.ts" />

// Import Skulpt from npm package (not CDN)
import Sk from 'skulpt'

type SkulptInstance = typeof Sk

function resolveSkulpt(): SkulptInstance | undefined {
  if (typeof window !== 'undefined' && window.Sk && Object.keys(window.Sk).length > 0) {
    return window.Sk
  }
  const globalSk = (globalThis as { Sk?: SkulptInstance }).Sk
  if (globalSk && Object.keys(globalSk).length > 0) {
    if (typeof window !== 'undefined') {
      window.Sk = globalSk
    }
    return globalSk
  }
  if (Sk && Object.keys(Sk).length > 0) {
    if (typeof window !== 'undefined') {
      window.Sk = Sk
    }
    return Sk
  }
  return typeof window !== 'undefined' ? window.Sk : undefined
}

// Make Skulpt available globally for compatibility
resolveSkulpt()

// TypeScript declaration for global Sk
declare global {
  interface Window {
    Sk: typeof Sk
  }
}

export interface ValidationError {
  line: number
  column: number
  message: string
  severity: 'error' | 'warning'
}

/**
 * Initialize Skulpt for Python parsing
 */
function initSkulpt(): SkulptInstance {
  const sk = resolveSkulpt()
  if (typeof sk === 'undefined') {
    throw new Error('Skulpt not loaded. Make sure skulpt.min.js is included.')
  }

  // Configure Skulpt for parsing only (no execution)
  sk.configure({
    output: () => {}, // No output needed for validation
    read: () => '', // No file reading needed
    __future__: sk.python3, // Use Python 3 syntax
  })

  return sk
}

/**
 * Validate Python script syntax and strata_fdtd v0.2 API patterns
 *
 * @param script - The Python script to validate
 * @returns Array of validation errors/warnings (empty if valid)
 */
export async function validatePythonScript(script: string): Promise<ValidationError[]> {
  const errors: ValidationError[] = []

  try {
    // Initialize Skulpt
    const sk = initSkulpt()

    // Parse Python syntax and build AST without executing module imports
    if (typeof sk.parse === 'function') {
      const parseResult = sk.parse('<stdin>', script)
      if (typeof sk.astFromParse === 'function') {
        sk.astFromParse(parseResult.cst, '<stdin>', parseResult.flags)
      }
    } else {
      // Fallback for mocked Skulpt instances in custom environments
      sk.importMainWithBody('<stdin>', false, script, true)
    }

    // Additional semantic checks for strata_fdtd v0.2 API (with legacy metamaterial support)
    const semanticErrors = checkStrataAPI(script)
    errors.push(...semanticErrors)
  } catch (error: unknown) {
    // Parse Skulpt error to extract line/column information
    const validationError = parseSkulptError(error)
    if (validationError) {
      errors.push(validationError)
    } else {
      const errMsg = error instanceof Error ? error.message : String(error)
      errors.push({
        line: 1,
        column: 1,
        message: `Syntax error: ${errMsg}`,
        severity: 'error',
      })
    }
  }

  return errors
}

/**
 * Parse Skulpt error message to extract line and column information
 */
function parseSkulptError(error: unknown): ValidationError | null {
  const errObj = error as {
    message?: string
    toString?: () => string
    traceback?: Array<{ lineno?: number; colno?: number }>
  }
  const rawMessage = errObj?.message || errObj?.toString?.() || String(error)

  // Skulpt error format: "SyntaxError: ... on line X"
  // or "ParseError: ... at line X column Y"
  const lineMatch = rawMessage.match(/line (\d+)/i)
  const columnMatch = rawMessage.match(/column (\d+)/i) || rawMessage.match(/col (\d+)/i)

  const tbLine = errObj?.traceback?.[0]?.lineno
  const tbCol = errObj?.traceback?.[0]?.colno

  const line = lineMatch ? parseInt(lineMatch[1], 10) : (tbLine ?? 1)
  const column = columnMatch ? parseInt(columnMatch[1], 10) : (tbCol ?? 1)

  // Extract the error message without line/column info
  let cleanMessage = rawMessage
    .replace(/^(SyntaxError|ParseError|IndentationError|TokenError):\s*/i, '')
    .replace(/\s+on line \d+/i, '')
    .replace(/\s+at line \d+ column \d+/i, '')
    .trim()

  // Make error messages more helpful
  cleanMessage = improveErrorMessage(cleanMessage)

  return {
    line,
    column,
    message: cleanMessage,
    severity: 'error',
  }
}

/**
 * Improve error messages to be more helpful
 */
function improveErrorMessage(message: string): string {
  const improvements: Record<string, string> = {
    'unexpected eof': 'Unexpected end of file. Did you forget to close a bracket or indent a block?',
    'eof in multi-line': 'Unexpected end of file. Did you forget to close a bracket, parenthesis, or multi-line string?',
    'invalid syntax': 'Invalid Python syntax. Check for missing colons, brackets, or incorrect indentation.',
    'bad input': 'Invalid Python syntax. Check for missing colons, brackets, or incorrect indentation.',
    'unindent does not match': 'Indentation error. Make sure your indentation is consistent (use spaces or tabs, not both).',
    'expected an indented block': 'Expected an indented block after colon (:). Add at least one indented line.',
    'unexpected indent': 'Unexpected indentation. Make sure indentation matches the previous block level.',
  }

  const lower = message.toLowerCase()
  for (const [pattern, improvement] of Object.entries(improvements)) {
    if (lower.includes(pattern)) {
      return improvement
    }
  }

  return message
}

/**
 * Replace comments and string literals with whitespace while preserving exact
 * character offsets and newlines so line numbers remain accurate.
 */
function maskCommentsAndStrings(script: string): string {
  const chars = script.split('')
  const n = chars.length
  let i = 0

  while (i < n) {
    const ch = chars[i]

    // Line comment
    if (ch === '#') {
      while (i < n && chars[i] !== '\n') {
        chars[i] = ' '
        i++
      }
      continue
    }

    // Triple-quoted string
    if (
      (ch === '"' || ch === "'") &&
      chars[i + 1] === ch &&
      chars[i + 2] === ch
    ) {
      const quote = ch
      chars[i] = ' '
      chars[i + 1] = ' '
      chars[i + 2] = ' '
      i += 3
      while (i < n) {
        if (chars[i] === '\\' && i + 1 < n) {
          if (chars[i] !== '\n') chars[i] = ' '
          if (chars[i + 1] !== '\n') chars[i + 1] = ' '
          i += 2
          continue
        }
        if (chars[i] === quote && chars[i + 1] === quote && chars[i + 2] === quote) {
          chars[i] = ' '
          chars[i + 1] = ' '
          chars[i + 2] = ' '
          i += 3
          break
        }
        if (chars[i] !== '\n') {
          chars[i] = ' '
        }
        i++
      }
      continue
    }

    // Single-quoted or double-quoted string
    if (ch === '"' || ch === "'") {
      const quote = ch
      chars[i] = ' '
      i++
      while (i < n && chars[i] !== '\n') {
        if (chars[i] === '\\' && i + 1 < n) {
          chars[i] = ' '
          if (chars[i + 1] !== '\n') chars[i + 1] = ' '
          i += 2
          continue
        }
        if (chars[i] === quote) {
          chars[i] = ' '
          i++
          break
        }
        chars[i] = ' '
        i++
      }
      continue
    }

    i++
  }

  return chars.join('')
}

function lineAtOffset(script: string, offset: number): number {
  return script.substring(0, offset).split('\n').length
}

const STRATA_SYMBOLS_REGEX =
  /\b(?:FDTDSolver|GPUFDTDSolver|BatchedGPUFDTDSolver|UniformGrid|NonuniformGrid|GaussianPulse|AudioFileWaveform|MembraneSource|CircularMembraneSource|RectangularMembraneSource|PML|RigidBoundary|RadiationImpedance|MaterializedGeometry|PorousMaterial|SimpleMaterial|ViscoelasticSolid|Box|Sphere|Cylinder|Cone|Horn|Union|Difference|Intersection|HelmholtzResonator|LoudspeakerEnclosure|Scene)\b/

/**
 * Check for common strata_fdtd v0.2 API mistakes (with backward-compatible
 * deprecation warnings for legacy `metamaterial` / `Scene` snippets).
 */
function checkStrataAPI(script: string): ValidationError[] {
  const warnings: ValidationError[] = []
  const code = maskCommentsAndStrings(script)

  const hasStrataImport =
    /\bfrom\s+strata_fdtd(?:\.[\w.]+)?\s+import\b/.test(code) ||
    /\bimport\s+strata_fdtd\b/.test(code)

  const legacyImportMatch =
    /\b(?:from\s+metamaterial(?:\.[\w.]+)?\s+import|import\s+metamaterial)\b/.exec(code)

  if (legacyImportMatch) {
    warnings.push({
      line: lineAtOffset(script, legacyImportMatch.index),
      column: 1,
      message: "Deprecated 'metamaterial' import. Use 'from strata_fdtd import ...' instead.",
      severity: 'warning',
    })
  } else if (!hasStrataImport && STRATA_SYMBOLS_REGEX.test(code)) {
    warnings.push({
      line: 1,
      column: 1,
      message: 'Missing strata_fdtd import. Add: from strata_fdtd import ...',
      severity: 'warning',
    })
  }

  // Check for undefined grid before FDTDSolver(grid=grid) or FDTDSolver(grid)
  const solverGridMatch =
    /\bFDTDSolver\s*\([\s\S]*?\bgrid\s*=\s*grid\b|\bFDTDSolver\s*\(\s*grid\s*[,)]/.exec(code)
  if (solverGridMatch) {
    const gridDefMatch = /\bgrid\s*=(?!=)/.exec(code)
    if (!gridDefMatch || solverGridMatch.index < gridDefMatch.index) {
      warnings.push({
        line: lineAtOffset(script, solverGridMatch.index),
        column: 1,
        message: 'FDTDSolver() references grid before it is defined. Define grid first.',
        severity: 'warning',
      })
    }
  }

  // Legacy Scene checks (gentle warning, non-blocking)
  const sceneGridMatch = /\bScene\s*\(\s*grid\s*\)/.exec(code)
  if (sceneGridMatch) {
    const gridDefMatch = /\bgrid\s*=(?!=)/.exec(code)
    if (!gridDefMatch || sceneGridMatch.index < gridDefMatch.index) {
      warnings.push({
        line: lineAtOffset(script, sceneGridMatch.index),
        column: 1,
        message: 'Scene() references grid before it is defined. Define grid first.',
        severity: 'warning',
      })
    }
  }

  const sceneCallMatch = /\bScene\s*\(/.exec(code)
  if (sceneCallMatch) {
    warnings.push({
      line: lineAtOffset(script, sceneCallMatch.index),
      column: 1,
      message:
        "Deprecated 'Scene' class. Configure FDTDSolver directly with solver.add_source(), solver.add_probe(), and solver.add_boundary().",
      severity: 'warning',
    })
  }

  // Check for non-positive resolution / base_resolution
  const resRegex = /\b(?:base_)?resolution\s*=\s*([+-]?\d+(?:\.\d*)?(?:e[+-]?\d+)?|[+-]?\.\d+(?:e[+-]?\d+)?)/gi
  let resMatch: RegExpExecArray | null
  while ((resMatch = resRegex.exec(code)) !== null) {
    const resVal = Number(resMatch[1])
    if (!Number.isNaN(resVal) && resVal <= 0) {
      warnings.push({
        line: lineAtOffset(script, resMatch.index),
        column: 1,
        message: 'Grid resolution should be positive.',
        severity: 'error',
      })
    }
  }

  // Check for invalid grid shape (must be 3 positive integers or identifiers)
  const shapeRegex = /\bshape\s*=\s*\(([^)]*)\)/gi
  let shapeMatch: RegExpExecArray | null
  while ((shapeMatch = shapeRegex.exec(code)) !== null) {
    const rawParts = shapeMatch[1].split(',').map(v => v.trim())
    // Allow trailing comma in 3-tuple: (100, 100, 100,)
    const shapeValues =
      rawParts.length > 1 && rawParts[rawParts.length - 1] === ''
        ? rawParts.slice(0, -1)
        : rawParts

    if (shapeValues.length !== 3 || shapeValues.some(v => v === '')) {
      warnings.push({
        line: lineAtOffset(script, shapeMatch.index),
        column: 1,
        message: 'Grid shape must have exactly 3 dimensions (x, y, z).',
        severity: 'error',
      })
    } else {
      for (const val of shapeValues) {
        // Allow variable names / identifiers (e.g. nx, ny, nz)
        if (/^[A-Za-z_]\w*$/.test(val)) {
          continue
        }
        if (!/^\d+$/.test(val) || parseInt(val, 10) <= 0) {
          warnings.push({
            line: lineAtOffset(script, shapeMatch.index),
            column: 1,
            message: 'Grid shape dimensions must be positive integers.',
            severity: 'error',
          })
          break
        }
      }
    }
  }

  // Check for invalid PML depth
  const pmlDepthRegex = /\bPML\s*\([^)]*\bdepth\s*=\s*([+-]?\d+(?:\.\d+)?)/gi
  let pmlMatch: RegExpExecArray | null
  while ((pmlMatch = pmlDepthRegex.exec(code)) !== null) {
    const depthStr = pmlMatch[1]
    if (!/^\+?\d+$/.test(depthStr) || parseInt(depthStr, 10) <= 0) {
      warnings.push({
        line: lineAtOffset(script, pmlMatch.index),
        column: 1,
        message: 'PML depth must be a positive integer.',
        severity: 'error',
      })
    }
  }

  // Check for non-positive GaussianPulse frequency
  const freqRegex = /\bfrequency\s*=\s*([+-]?\d+(?:\.\d*)?(?:e[+-]?\d+)?|[+-]?\.\d+(?:e[+-]?\d+)?)/gi
  let freqMatch: RegExpExecArray | null
  while ((freqMatch = freqRegex.exec(code)) !== null) {
    const freqVal = Number(freqMatch[1])
    if (!Number.isNaN(freqVal) && freqVal <= 0) {
      warnings.push({
        line: lineAtOffset(script, freqMatch.index),
        column: 1,
        message: 'Source frequency must be positive.',
        severity: 'error',
      })
    }
  }

  return warnings
}

/**
 * Initialize Skulpt (now imported from npm, no dynamic loading needed)
 */
export async function loadSkulpt(): Promise<void> {
  // Skulpt is now imported at module level from npm package
  // This function kept for API compatibility
  const sk = resolveSkulpt()
  if (typeof sk === 'undefined') {
    throw new Error('Skulpt failed to initialize from npm package')
  }
  return Promise.resolve()
}
