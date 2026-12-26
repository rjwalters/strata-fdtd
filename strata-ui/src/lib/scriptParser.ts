/**
 * Script parser for FDTD simulation Python scripts
 *
 * Extracts simulation parameters, materials/geometry, sources, probes, and
 * boundaries from strata_fdtd v0.2 Python scripts (while maintaining backward
 * compatibility with legacy Scene snippets).
 */

export interface GridInfo {
  shape: [number, number, number]
  resolution: number
  extent: [number, number, number]
  type: 'uniform' | 'nonuniform'
}

export interface MaterialRegion {
  id: string
  type: 'rectangle' | 'sphere'
  center: [number, number, number]
  size?: [number, number, number]  // for rectangle / Box
  radius?: number  // for sphere / Sphere
  material: string
}

export interface SourceInfo {
  id: string
  type: string  // e.g., 'GaussianPulse', 'CircularMembraneSource', 'ContinuousWave'
  position: [number, number, number]
  frequency?: number
  amplitude?: number
}

export interface ProbeInfo {
  id: string
  position: [number, number, number]
  name?: string
}

export interface BoundaryInfo {
  id: string
  type: string  // e.g., 'PML', 'RigidBoundary', 'RadiationImpedance'
  depth?: number
  axis?: string
}

export interface SimulationAST {
  grid: GridInfo | null
  materials: MaterialRegion[]
  sources: SourceInfo[]
  probes: ProbeInfo[]
  boundaries?: BoundaryInfo[]
  hasValidGrid: boolean
  errors: string[]
}

interface CallMatch {
  callee: string
  args: string
  start: number
  end: number
  assignedTo?: string
}

const NUM = '[+-]?(?:\\d+\\.?\\d*|\\.\\d+)(?:e[+-]?\\d+)?'
const INT_ONLY_REGEX = /^[+-]?\d+$/

/**
 * Strip comments and triple-quoted docstrings while preserving string literals
 * inside code calls.
 */
function stripCommentsAndDocstrings(script: string): string {
  let out = ''
  const n = script.length
  let i = 0

  while (i < n) {
    const ch = script[i]

    // Line comment
    if (ch === '#') {
      while (i < n && script[i] !== '\n') {
        i++
      }
      continue
    }

    // Triple-quoted docstring / block string
    if (
      (ch === '"' || ch === "'") &&
      script[i + 1] === ch &&
      script[i + 2] === ch
    ) {
      const quote = ch
      i += 3
      while (i < n) {
        if (script[i] === '\\' && i + 1 < n) {
          i += 2
          continue
        }
        if (script[i] === quote && script[i + 1] === quote && script[i + 2] === quote) {
          i += 3
          break
        }
        if (script[i] === '\n') {
          out += '\n'
        }
        i++
      }
      continue
    }

    // Single-line string literal (keep intact so probe/material names remain readable)
    if (ch === '"' || ch === "'") {
      const quote = ch
      out += ch
      i++
      while (i < n && script[i] !== '\n') {
        if (script[i] === '\\' && i + 1 < n) {
          out += script[i] + script[i + 1]
          i += 2
          continue
        }
        out += script[i]
        if (script[i] === quote) {
          i++
          break
        }
        i++
      }
      continue
    }

    out += ch
    i++
  }

  return out
}

/**
 * Extract calls matching `calleeRegex` (which must end before `(`) with balanced
 * parentheses so nested tuples and nested constructor calls parse cleanly.
 */
function extractCalls(code: string, calleeRegex: RegExp): CallMatch[] {
  const results: CallMatch[] = []
  const regex = new RegExp(calleeRegex.source, calleeRegex.flags.includes('g') ? calleeRegex.flags : `${calleeRegex.flags}g`)

  let match: RegExpExecArray | null
  while ((match = regex.exec(code)) !== null) {
    const start = match.index
    let cursor = start + match[0].length
    while (cursor < code.length && /\s/.test(code[cursor])) {
      cursor++
    }
    if (code[cursor] !== '(') {
      continue
    }

    const argsStart = cursor + 1
    let depth = 1
    let j = argsStart
    while (j < code.length && depth > 0) {
      const c = code[j]
      if (c === '"' || c === "'") {
        const q = c
        j++
        while (j < code.length) {
          if (code[j] === '\\') {
            j += 2
            continue
          }
          if (code[j] === q) {
            break
          }
          j++
        }
      } else if (c === '(') {
        depth++
      } else if (c === ')') {
        depth--
        if (depth === 0) {
          break
        }
      }
      j++
    }

    if (depth === 0) {
      // Check if assigned to a variable on the same statement line: `var_name = Callee(`
      const prefix = code.slice(0, start)
      const assignMatch = prefix.match(/(?:^|\n)\s*([A-Za-z_]\w*)\s*=\s*$/)
      results.push({
        callee: match[0].trim(),
        args: code.slice(argsStart, j),
        start,
        end: j + 1,
        assignedTo: assignMatch ? assignMatch[1] : undefined,
      })
    }
  }

  return results
}

function extractNumberArg(args: string, name: string): number | undefined {
  const re = new RegExp(`\\b${name}\\s*=\\s*(${NUM})`, 'i')
  const m = args.match(re)
  return m ? Number(m[1]) : undefined
}

function extractStringArg(args: string, name: string): string | undefined {
  const re = new RegExp(`\\b${name}\\s*=\\s*["']([^"']+)["']`, 'i')
  const m = args.match(re)
  return m ? m[1] : undefined
}

function extractTuple3Raw(
  args: string,
  name?: string
): [string, string, string] | null {
  const pattern = name
    ? `\\b${name}\\s*=\\s*\\(\\s*(${NUM})\\s*,\\s*(${NUM})\\s*,\\s*(${NUM})\\s*,?\\s*\\)`
    : `(?:^|,)\\s*\\(\\s*(${NUM})\\s*,\\s*(${NUM})\\s*,\\s*(${NUM})\\s*,?\\s*\\)`
  const m = args.match(new RegExp(pattern, 'i'))
  if (!m) return null
  return [m[1], m[2], m[3]]
}

function extractTuple3Numbers(
  args: string,
  name?: string
): [number, number, number] | null {
  const raw = extractTuple3Raw(args, name)
  if (!raw) return null
  return [Number(raw[0]), Number(raw[1]), Number(raw[2])]
}

/**
 * Convert a 3-tuple literal to physical coordinates in meters.
 * In strata_fdtd v0.2, integer tuples like (25, 50, 50) on a UniformGrid
 * denote grid cell indices while float tuples like (0.025, 0.05, 0.05) denote meters.
 */
function tupleToPhysicalPosition(
  raw: [string, string, string],
  grid: GridInfo | null
): [number, number, number] {
  const nums: [number, number, number] = [Number(raw[0]), Number(raw[1]), Number(raw[2])]
  const allIntegers =
    INT_ONLY_REGEX.test(raw[0]) &&
    INT_ONLY_REGEX.test(raw[1]) &&
    INT_ONLY_REGEX.test(raw[2])

  if (allIntegers && grid && grid.type === 'uniform') {
    const withinShape =
      nums[0] >= 0 &&
      nums[0] < grid.shape[0] &&
      nums[1] >= 0 &&
      nums[1] < grid.shape[1] &&
      nums[2] >= 0 &&
      nums[2] < grid.shape[2]
    if (withinShape) {
      return [
        nums[0] * grid.resolution,
        nums[1] * grid.resolution,
        nums[2] * grid.resolution,
      ]
    }
  }

  return nums
}

/**
 * Compute exact physical extent along one axis of `NonuniformGrid.from_stretch`,
 * matching `NonuniformGrid._generate_stretched_coords` and `physical_extent()`.
 */
function computeStretchedAxisExtent(
  n: number,
  baseDx: number,
  stretch: number,
  centerFine: boolean
): number {
  if (stretch === 1.0 || n <= 1) {
    return n * baseDx
  }

  let coords: number[] = []
  if (centerFine) {
    const nHalf = Math.floor(n / 2)
    const sizes: number[] = []
    const positions: number[] = []
    let cum = 0
    for (let i = 0; i < nHalf; i++) {
      const sz = baseDx * Math.pow(stretch, i)
      sizes.push(sz)
      cum += sz
      positions.push(cum - sizes[0] / 2)
    }

    if (n % 2 === 0) {
      const left: number[] = []
      for (let i = nHalf - 1; i >= 0; i--) {
        left.push(-positions[i] - sizes[i] / 2)
      }
      const right: number[] = []
      for (let i = 0; i < nHalf; i++) {
        right.push(positions[i] + sizes[i] / 2)
      }
      coords = [...left, ...right]
    } else {
      const left: number[] = []
      for (let i = nHalf - 1; i >= 0; i--) {
        left.push(-positions[i] - sizes[i] / 2)
      }
      const right: number[] = []
      for (let i = 1; i < nHalf; i++) {
        right.push(positions[i] + sizes[i] / 2)
      }
      coords = [...left, 0.0, ...right]
    }

    const first = coords[0]
    coords = coords.map(c => c - first + baseDx / 2)
  } else {
    let cum = 0
    for (let i = 0; i < n; i++) {
      const sz = baseDx * Math.pow(stretch, i)
      cum += sz
      coords.push(cum - sz / 2)
    }
  }

  const dx0 = coords[1] - coords[0]
  const dxLast = coords[coords.length - 1] - coords[coords.length - 2]
  return coords[coords.length - 1] - coords[0] + dxLast / 2 + dx0 / 2
}

/**
 * Parse Python script to extract simulation configuration
 */
export function parseScript(script: string): SimulationAST {
  const errors: string[] = []

  try {
    const cleanCode = stripCommentsAndDocstrings(script)

    // Extract grid configuration
    const grid = parseGrid(cleanCode, errors)

    // Extract materials / SDF primitives
    const materials = parseMaterials(cleanCode, grid, errors)

    // Extract sources
    const sources = parseSources(cleanCode, grid, errors)

    // Extract probes
    const probes = parseProbes(cleanCode, grid, errors)

    // Extract boundaries
    const boundaries = parseBoundaries(cleanCode)

    return {
      grid,
      materials,
      sources,
      probes,
      boundaries,
      hasValidGrid: grid !== null,
      errors,
    }
  } catch (error) {
    errors.push(`Parse error: ${error instanceof Error ? error.message : String(error)}`)
    return {
      grid: null,
      materials: [],
      sources: [],
      probes: [],
      boundaries: [],
      hasValidGrid: false,
      errors,
    }
  }
}

/**
 * Parse grid configuration from script.
 * Supports:
 * - UniformGrid(shape=(nx, ny, nz), resolution=dx)
 * - FDTDSolver(shape=(nx, ny, nz), resolution=dx, ...)
 * - NonuniformGrid.from_stretch(shape=(nx, ny, nz), base_resolution=dx, ...)
 */
function parseGrid(code: string, errors: string[]): GridInfo | null {
  // 1. Try UniformGrid(...)
  const uniformCalls = extractCalls(code, /\bUniformGrid\b/g)
  for (const call of uniformCalls) {
    const shape =
      extractTuple3Numbers(call.args, 'shape') ??
      extractTuple3Numbers(call.args)
    const resolution =
      extractNumberArg(call.args, 'resolution') ??
      (() => {
        const posMatch = call.args.match(/\)\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?)/i)
        return posMatch ? Number(posMatch[1]) : undefined
      })()

    if (
      shape &&
      shape.every(n => Number.isInteger(n) && n > 0) &&
      resolution !== undefined &&
      resolution > 0
    ) {
      return {
        shape,
        resolution,
        extent: [
          shape[0] * resolution,
          shape[1] * resolution,
          shape[2] * resolution,
        ],
        type: 'uniform',
      }
    }
  }

  // 2. Try NonuniformGrid.from_stretch(...)
  const stretchCalls = extractCalls(code, /\bNonuniformGrid\.from_stretch\b/g)
  for (const call of stretchCalls) {
    const shape =
      extractTuple3Numbers(call.args, 'shape') ??
      extractTuple3Numbers(call.args)
    const baseResolution = extractNumberArg(call.args, 'base_resolution')

    if (
      shape &&
      shape.every(n => Number.isInteger(n) && n > 0) &&
      baseResolution !== undefined &&
      baseResolution > 0
    ) {
      const stretchX = extractNumberArg(call.args, 'stretch_x') ?? 1.0
      const stretchY = extractNumberArg(call.args, 'stretch_y') ?? 1.0
      const stretchZ = extractNumberArg(call.args, 'stretch_z') ?? 1.0
      const centerFineMatch = call.args.match(/\bcenter_fine\s*=\s*(True|False)/)
      const centerFine = centerFineMatch ? centerFineMatch[1] === 'True' : true

      const extent: [number, number, number] = [
        computeStretchedAxisExtent(shape[0], baseResolution, stretchX, centerFine),
        computeStretchedAxisExtent(shape[1], baseResolution, stretchY, centerFine),
        computeStretchedAxisExtent(shape[2], baseResolution, stretchZ, centerFine),
      ]

      return {
        shape,
        resolution: baseResolution,
        extent,
        type: 'nonuniform',
      }
    }
  }

  // 3. Try FDTDSolver(shape=(...), resolution=...) inline uniform grid
  const solverCalls = extractCalls(code, /\b(?:GPU)?FDTDSolver\b/g)
  for (const call of solverCalls) {
    const shape = extractTuple3Numbers(call.args, 'shape')
    const resolution = extractNumberArg(call.args, 'resolution')

    if (
      shape &&
      shape.every(n => Number.isInteger(n) && n > 0) &&
      resolution !== undefined &&
      resolution > 0
    ) {
      return {
        shape,
        resolution,
        extent: [
          shape[0] * resolution,
          shape[1] * resolution,
          shape[2] * resolution,
        ],
        type: 'uniform',
      }
    }
  }

  // 4. Other NonuniformGrid forms without static shape + base_resolution
  if (/\bNonuniformGrid\b/i.test(code)) {
    errors.push('NonuniformGrid detected but not fully supported in preview yet')
    return null
  }

  errors.push('No valid grid configuration found')
  return null
}

/**
 * Parse material & SDF geometry regions from script.
 * Supports both legacy `add_rectangle` / `add_sphere` and real strata_fdtd v0.2
 * `Box(center=..., size=...)` / `Sphere(center=..., radius=...)` with
 * `MaterializedGeometry` or `register_material`.
 */
function parseMaterials(
  code: string,
  _grid: GridInfo | null,
  _errors: string[]
): MaterialRegion[] {
  const materials: MaterialRegion[] = []

  // Map variable -> custom material name from SimpleMaterial/PorousMaterial definitions
  const materialVarNames = new Map<string, string>()
  for (const matCall of extractCalls(code, /\b(?:SimpleMaterial|PorousMaterial|ViscoelasticSolid|DampingMaterial)\b/g)) {
    const matName =
      extractStringArg(matCall.args, 'name') ??
      (() => {
        const m = matCall.args.match(/^\s*["']([^"']+)["']/)
        return m ? m[1] : undefined
      })()
    if (matCall.assignedTo && matName) {
      materialVarNames.set(matCall.assignedTo, matName)
    }
  }

  // Map geometry variable -> material label via `set_material(region_var, MAT)`
  const regionMaterialMap = new Map<string, string>()
  for (const setMatCall of extractCalls(code, /\.set_material\b/g)) {
    const m = setMatCall.args.match(/^\s*([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)/)
    if (m) {
      const [, regionVar, matIdent] = m
      regionMaterialMap.set(
        regionVar,
        materialVarNames.get(matIdent) ?? matIdent.toLowerCase()
      )
    }
  }

  // Identify outer domain boxes wrapped in `MaterializedGeometry(domain_var)` so
  // we don't render the full-domain air bounding box as an interior solid obstacle.
  const outerDomainVars = new Set<string>()
  for (const mgCall of extractCalls(code, /\bMaterializedGeometry\b/g)) {
    const m = mgCall.args.match(/^\s*(?:geometry\s*=\s*)?([A-Za-z_]\w*)\b/)
    if (m) {
      outerDomainVars.add(m[1])
    }
  }

  // Default registered material fallback (e.g. `register_material(FIBERGLASS_48)` or `register_material(water)`)
  let defaultRegisteredMaterial: string | undefined
  for (const regCall of extractCalls(code, /\.register_material\b/g)) {
    const m = regCall.args.match(/^\s*(?:material\s*=\s*)?([A-Za-z_]\w*)/)
    if (m) {
      const ident = m[1]
      defaultRegisteredMaterial = materialVarNames.get(ident) ?? ident.toLowerCase()
      break
    }
  }

  let rectId = 0
  // 1a. Legacy: scene.add_rectangle(center=(x,y,z), size=(w,h,d), material="name")
  for (const call of extractCalls(code, /\badd_rectangle\b/g)) {
    const center = extractTuple3Numbers(call.args, 'center')
    const size = extractTuple3Numbers(call.args, 'size')
    const material = extractStringArg(call.args, 'material')
    if (center && size && material) {
      materials.push({
        id: `rect-${rectId++}`,
        type: 'rectangle',
        center,
        size,
        material,
      })
    }
  }

  // 1b. strata_fdtd v0.2: Box(center=(x,y,z), size=(w,h,d))
  for (const call of extractCalls(code, /\bBox\b/g)) {
    if (call.assignedTo && outerDomainVars.has(call.assignedTo)) {
      continue
    }
    const center = extractTuple3Numbers(call.args, 'center')
    const size = extractTuple3Numbers(call.args, 'size')
    if (center && size) {
      const material =
        extractStringArg(call.args, 'material') ??
        (call.assignedTo ? regionMaterialMap.get(call.assignedTo) : undefined) ??
        defaultRegisteredMaterial ??
        'solid'
      materials.push({
        id: `rect-${rectId++}`,
        type: 'rectangle',
        center,
        size,
        material,
      })
    }
  }

  let sphereId = 0
  // 2a. Legacy: scene.add_sphere(center=(x,y,z), radius=r, material="name")
  for (const call of extractCalls(code, /\badd_sphere\b/g)) {
    const center = extractTuple3Numbers(call.args, 'center')
    const radius = extractNumberArg(call.args, 'radius')
    const material = extractStringArg(call.args, 'material')
    if (center && radius !== undefined && material) {
      materials.push({
        id: `sphere-${sphereId++}`,
        type: 'sphere',
        center,
        radius,
        material,
      })
    }
  }

  // 2b. strata_fdtd v0.2: Sphere(center=(x,y,z), radius=r)
  for (const call of extractCalls(code, /\bSphere\b/g)) {
    if (call.assignedTo && outerDomainVars.has(call.assignedTo)) {
      continue
    }
    const center = extractTuple3Numbers(call.args, 'center')
    const radius = extractNumberArg(call.args, 'radius')
    if (center && radius !== undefined) {
      const material =
        extractStringArg(call.args, 'material') ??
        (call.assignedTo ? regionMaterialMap.get(call.assignedTo) : undefined) ??
        defaultRegisteredMaterial ??
        'solid'
      materials.push({
        id: `sphere-${sphereId++}`,
        type: 'sphere',
        center,
        radius,
        material,
      })
    }
  }

  return materials
}

/**
 * Parse sources from script.
 * Supports:
 * - GaussianPulse(position=(x,y,z), frequency=f, ...) (in any argument order, inline or via variable)
 * - GaussianPulse(position={'axis': a, 'index': idx}, frequency=f, source_type='plane')
 * - CircularMembraneSource / RectangularMembraneSource(center=(x,y,z), ...)
 * - Legacy ContinuousWave(frequency=f, position=(x,y,z), amplitude=a)
 */
function parseSources(
  code: string,
  grid: GridInfo | null,
  _errors: string[]
): SourceInfo[] {
  const rawSources: Array<{ offset: number; info: Omit<SourceInfo, 'id'> }> = []

  const membraneCalls = [
    ...extractCalls(code, /\bCircularMembraneSource\b/g),
    ...extractCalls(code, /\bRectangularMembraneSource\b/g),
  ]

  // Track GaussianPulse variables used strictly as carrier waveforms for MembraneSource/DelayedWaveform
  const waveformCarrierVars = new Set<string>()
  for (const dCall of extractCalls(code, /\bDelayedWaveform\b/g)) {
    const m = dCall.args.match(/\bsource\s*=\s*([A-Za-z_]\w*)|^\s*([A-Za-z_]\w*)/)
    const ref = m?.[1] ?? m?.[2]
    if (ref) waveformCarrierVars.add(ref)
  }
  for (const mCall of membraneCalls) {
    const m = mCall.args.match(/\bwaveform\s*=\s*([A-Za-z_]\w*)/)
    if (m) waveformCarrierVars.add(m[1])
  }

  // Map GaussianPulse variable -> frequency so MembraneSource can inherit frequency
  const pulseFreqByVar = new Map<string, number>()

  for (const call of extractCalls(code, /\bGaussianPulse\b/g)) {
    const freq = extractNumberArg(call.args, 'frequency')
    if (call.assignedTo && freq !== undefined) {
      pulseFreqByVar.set(call.assignedTo, freq)
    }

    // Skip GaussianPulse nested inside a MembraneSource or used purely as a carrier waveform
    const insideMembrane = membraneCalls.some(
      mc => call.start > mc.start && call.end <= mc.end
    )
    if (insideMembrane) {
      continue
    }
    if (call.assignedTo && waveformCarrierVars.has(call.assignedTo)) {
      continue
    }

    const posRaw =
      extractTuple3Raw(call.args, 'position') ??
      extractTuple3Raw(call.args)
    const amp = extractNumberArg(call.args, 'amplitude')

    if (posRaw && freq !== undefined) {
      const position = tupleToPhysicalPosition(posRaw, grid)
      const info: Omit<SourceInfo, 'id'> = {
        type: 'GaussianPulse',
        position,
        frequency: freq,
      }
      if (amp !== undefined) {
        info.amplitude = amp
      }
      rawSources.push({ offset: call.start, info })
      continue
    }

    // Planar GaussianPulse: position={'axis': 2, 'index': 20}, source_type='plane'
    const planeAxisMatch = call.args.match(/["']axis["']\s*:\s*(\d+)/)
    const planeIdxMatch = call.args.match(/["']index["']\s*:\s*(\d+)/)
    if (planeAxisMatch && planeIdxMatch && freq !== undefined) {
      const axis = parseInt(planeAxisMatch[1], 10)
      const idx = parseInt(planeIdxMatch[1], 10)
      const position: [number, number, number] = grid
        ? [grid.extent[0] / 2, grid.extent[1] / 2, grid.extent[2] / 2]
        : [0, 0, 0]
      if (grid && axis >= 0 && axis <= 2) {
        position[axis] = idx * grid.resolution
      }
      const info: Omit<SourceInfo, 'id'> = {
        type: 'GaussianPulse',
        position,
        frequency: freq,
      }
      if (amp !== undefined) {
        info.amplitude = amp
      }
      rawSources.push({ offset: call.start, info })
    }
  }

  // Membrane sources
  for (const call of membraneCalls) {
    const center = extractTuple3Numbers(call.args, 'center')
    if (!center) continue

    let frequency = extractNumberArg(call.args, 'frequency')
    if (frequency === undefined) {
      const wfVarMatch = call.args.match(/\bwaveform\s*=\s*([A-Za-z_]\w*)/)
      if (wfVarMatch && pulseFreqByVar.has(wfVarMatch[1])) {
        frequency = pulseFreqByVar.get(wfVarMatch[1])
      }
    }

    const info: Omit<SourceInfo, 'id'> = {
      type: call.callee,
      position: center,
    }
    if (frequency !== undefined) {
      info.frequency = frequency
    }
    rawSources.push({ offset: call.start, info })
  }

  // Legacy ContinuousWave sources
  for (const call of extractCalls(code, /\bContinuousWave\b/g)) {
    const freq = extractNumberArg(call.args, 'frequency')
    const posRaw =
      extractTuple3Raw(call.args, 'position') ??
      extractTuple3Raw(call.args)
    const amp = extractNumberArg(call.args, 'amplitude')

    if (posRaw && freq !== undefined) {
      rawSources.push({
        offset: call.start,
        info: {
          type: 'ContinuousWave',
          position: tupleToPhysicalPosition(posRaw, grid),
          frequency: freq,
          amplitude: amp,
        },
      })
    }
  }

  rawSources.sort((a, b) => a.offset - b.offset)

  return rawSources.map((entry, idx) => ({
    id: `source-${idx}`,
    ...entry.info,
  }))
}

/**
 * Parse probes (and virtual microphones) from script.
 * Supports:
 * - solver.add_probe("receiver", position=(x, y, z))
 * - solver.add_probe("receiver", (x, y, z))
 * - solver.add_probe(name="receiver", position=(x, y, z))
 * - scene.add_probe(position=(x, y, z), name="receiver")
 * - solver.add_microphone(position=(x, y, z), name="mic")
 */
function parseProbes(
  code: string,
  grid: GridInfo | null,
  _errors: string[]
): ProbeInfo[] {
  const probes: ProbeInfo[] = []
  let probeId = 0

  for (const call of [
    ...extractCalls(code, /\badd_probe\b/g),
    ...extractCalls(code, /\badd_microphone\b/g),
  ].sort((a, b) => a.start - b.start)) {
    const posRaw =
      extractTuple3Raw(call.args, 'position') ??
      extractTuple3Raw(call.args)
    if (!posRaw) continue

    const kwName = extractStringArg(call.args, 'name')
    const posNameMatch = call.args.match(/^\s*["']([^"']+)["']\s*,/)
    const name = kwName ?? (posNameMatch ? posNameMatch[1] : undefined)

    probes.push({
      id: `probe-${probeId++}`,
      position: tupleToPhysicalPosition(posRaw, grid),
      name: name || undefined,
    })
  }

  return probes
}

/**
 * Parse boundary condition calls: solver.add_boundary(PML(depth=10, ...))
 */
function parseBoundaries(code: string): BoundaryInfo[] {
  const boundaries: BoundaryInfo[] = []
  let boundaryId = 0

  for (const call of extractCalls(code, /\badd_boundary\b/g)) {
    const pmlCalls = extractCalls(call.args, /\bPML\b/g)
    if (pmlCalls.length > 0) {
      const pml = pmlCalls[0]
      const depth =
        extractNumberArg(pml.args, 'depth') ??
        (() => {
          const m = pml.args.match(/^\s*(\d+)\b/)
          return m ? Number(m[1]) : 10
        })()
      const axis = extractStringArg(pml.args, 'axis') ?? 'all'
      boundaries.push({
        id: `boundary-${boundaryId++}`,
        type: 'PML',
        depth,
        axis,
      })
      continue
    }

    if (/\bRigidBoundary\b/.test(call.args)) {
      boundaries.push({
        id: `boundary-${boundaryId++}`,
        type: 'RigidBoundary',
      })
      continue
    }

    const radCalls = extractCalls(call.args, /\bRadiationImpedance\b/g)
    if (radCalls.length > 0) {
      boundaries.push({
        id: `boundary-${boundaryId++}`,
        type: 'RadiationImpedance',
        axis: extractStringArg(radCalls[0].args, 'axis'),
      })
      continue
    }

    if (/\bABCFirstOrder\b/.test(call.args)) {
      boundaries.push({
        id: `boundary-${boundaryId++}`,
        type: 'ABCFirstOrder',
      })
    }
  }

  return boundaries
}

/**
 * Get default template script using real strata_fdtd v0.2 API
 */
export function getDefaultScript(): string {
  return `from strata_fdtd import Box, FDTDSolver, GaussianPulse, PML, UniformGrid
from strata_fdtd.materials import FIBERGLASS_48

# Create a uniform grid (100 x 100 x 100 cells @ 1 mm)
grid = UniformGrid(
    shape=(100, 100, 100),
    resolution=1e-3,  # 1 mm resolution
)

# Create the FDTD solver with absorbing PML boundaries
solver = FDTDSolver(grid=grid)
solver.add_boundary(PML(depth=10))

# Add a porous absorber block at the center of the domain
absorber = Box(
    center=(0.05, 0.05, 0.05),
    size=(0.02, 0.02, 0.02),
)
absorber_id = solver.register_material(FIBERGLASS_48)
solver.set_material_region(absorber.voxelize(grid), absorber_id)

# Add a 40 kHz Gaussian pulse source
solver.add_source(
    GaussianPulse(
        position=(0.025, 0.05, 0.05),
        frequency=40e3,  # 40 kHz
    )
)

# Add a probe to record pressure
solver.add_probe(
    "receiver",
    position=(0.075, 0.05, 0.05),
)

# Run simulation for 0.3 ms
duration = 3e-4
solver.run(duration=duration, output_file="results.h5")
`
}
