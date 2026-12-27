import fs from "node:fs";
import path from "node:path";
import { describe, it, expect } from "vitest";
import { loadSkulpt, validatePythonScript } from "../pythonValidator";
import { getDefaultScript, parseScript } from "../scriptParser";

const EXAMPLES_DIR = path.resolve(
  __dirname,
  "../../../../strata-web/public/examples"
);

describe("pythonValidator", () => {
  it("initializes Skulpt cleanly via loadSkulpt()", async () => {
    await expect(loadSkulpt()).resolves.toBeUndefined();
  });

  it("validates strata_fdtd v0.2 scripts with from-import and module-import", async () => {
    const fromImportScript = `
from strata_fdtd import FDTDSolver, GaussianPulse, PML, UniformGrid

grid = UniformGrid(shape=(100, 100, 100), resolution=1e-3)
solver = FDTDSolver(grid=grid)
solver.add_boundary(PML(depth=10))
solver.add_source(GaussianPulse(position=(0.025, 0.05, 0.05), frequency=40e3))
solver.add_probe("receiver", position=(0.075, 0.05, 0.05))
`;
    expect(await validatePythonScript(fromImportScript)).toEqual([]);

    const moduleImportScript = `
import strata_fdtd as sf

solver = sf.FDTDSolver(shape=(64, 64, 64), resolution=2e-3)
solver.add_boundary(sf.PML(depth=8))
`;
    expect(await validatePythonScript(moduleImportScript)).toEqual([]);
  });

  it("validates getDefaultScript() with zero errors or warnings", async () => {
    const errors = await validatePythonScript(getDefaultScript());
    expect(errors).toEqual([]);
  });

  it("accepts legacy metamaterial imports with a gentle deprecation warning (not an error)", async () => {
    const legacyScript = `
from metamaterial import UniformGrid

grid = UniformGrid(shape=(100, 100, 100), resolution=1e-3)
`;
    const results = await validatePythonScript(legacyScript);
    const blockingErrors = results.filter((e) => e.severity === "error");
    const warnings = results.filter((e) => e.severity === "warning");

    expect(blockingErrors).toHaveLength(0);
    expect(warnings.length).toBeGreaterThan(0);
    expect(warnings[0].message).toContain("from strata_fdtd import");
  });

  it("warns with strata_fdtd message when FDTD classes are used without importing strata_fdtd", async () => {
    const missingImportScript = `
grid = UniformGrid(shape=(100, 100, 100), resolution=1e-3)
solver = FDTDSolver(grid=grid)
`;
    const results = await validatePythonScript(missingImportScript);

    expect(results).toContainEqual(
      expect.objectContaining({
        severity: "warning",
        message: "Missing strata_fdtd import. Add: from strata_fdtd import ...",
      })
    );
  });

  it("does not emit false-positive import warnings for comments mentioning UniformGrid", async () => {
    const commentOnly = `
# UniformGrid and FDTDSolver example placeholder
x = 1 + 2
`;
    expect(await validatePythonScript(commentOnly)).toEqual([]);
  });

  it("warns when FDTDSolver references grid before grid is defined", async () => {
    const script = `
from strata_fdtd import FDTDSolver, UniformGrid

solver = FDTDSolver(grid=grid)
grid = UniformGrid(shape=(100, 100, 100), resolution=1e-3)
`;
    const results = await validatePythonScript(script);

    expect(results).toContainEqual(
      expect.objectContaining({
        severity: "warning",
        message: "FDTDSolver() references grid before it is defined. Define grid first.",
      })
    );
  });

  it("detects Python syntax errors with line information", async () => {
    const badSyntax = `from strata_fdtd import UniformGrid
for i in range(5)
    print(i)
`;
    const results = await validatePythonScript(badSyntax);

    expect(results).toHaveLength(1);
    expect(results[0].severity).toBe("error");
    expect(results[0].line).toBe(2);
  });

  it("reports errors for negative resolution, invalid grid shape, and non-positive PML depth", async () => {
    const invalidParams = `
from strata_fdtd import FDTDSolver, GaussianPulse, PML, UniformGrid

grid = UniformGrid(shape=(100, 100), resolution=-1e-3)
solver = FDTDSolver(grid=grid)
solver.add_boundary(PML(depth=0))
solver.add_source(GaussianPulse(position=(0.01, 0.01, 0.01), frequency=-500))
`;
    const results = await validatePythonScript(invalidParams);
    const messages = results
      .filter((r) => r.severity === "error")
      .map((r) => r.message);

    expect(messages).toContain("Grid resolution should be positive.");
    expect(messages).toContain("Grid shape must have exactly 3 dimensions (x, y, z).");
    expect(messages).toContain("PML depth must be a positive integer.");
    expect(messages).toContain("Source frequency must be positive.");
  });

  describe("grid shape checks", () => {
    const errorsFor = async (line: string) =>
      (await validatePythonScript(`from strata_fdtd import UniformGrid\nn = 10\n${line}\n`))
        .filter((e) => e.severity === "error");

    it.each([
      "a = np.zeros(shape=(3, 4))",
      "grid = UniformGrid(shape=(2*n, n, n), resolution=1e-3)",
      "grid = UniformGrid(shape=(int(0.1/1e-3), 100, 100), resolution=1e-3)",
      "grid = UniformGrid(shape=(1_000, 100, 100,), resolution=1e-3)",
    ])("accepts %s", async (line) => {
      expect(await errorsFor(line)).toEqual([]);
    });

    it.each([
      "grid = UniformGrid(shape=(10, 10), resolution=1e-3)",
      "grid = UniformGrid(resolution=1e-3, shape=(10, 0, 10))",
      "grid = UniformGrid(shape=(10, 10.5, 10), resolution=1e-3)",
    ])("rejects %s", async (line) => {
      const errors = await errorsFor(line);
      expect(errors).toHaveLength(1);
      expect(errors[0].line).toBe(3);
    });
  });

  describe("bundled strata-web/public/examples/*.py validation and parsing", () => {
    const exampleFiles = fs
      .readdirSync(EXAMPLES_DIR)
      .filter((file) => file.endsWith(".py"))
      .sort();

    it("discovers all 14 bundled Python examples", () => {
      expect(exampleFiles).toEqual([
        "absorber-thickness-sweep.py",
        "acoustic-lens.py",
        "basic-pulse.py",
        "doppler-effect.py",
        "interference.py",
        "noise-barrier.py",
        "nonuniform-grid.py",
        "phased-array.py",
        "pzt-transducer.py",
        "resonant-cavity.py",
        "room-acoustics.py",
        "sonic-crystal.py",
        "template.py",
        "ultrasound-bscan.py",
      ]);
    });

    // These compute some positions, so the preview says what it cannot show.
    const computesPositions = [
      "absorber-thickness-sweep.py",
      "interference.py",
      "noise-barrier.py",
      "phased-array.py",
      "room-acoustics.py",
      "sonic-crystal.py",
      "ultrasound-bscan.py",
    ];

    for (const filename of exampleFiles) {
      it(`validates and parses ${filename} without any errors or warnings`, async () => {
        const fullPath = path.join(EXAMPLES_DIR, filename);
        const content = fs.readFileSync(fullPath, "utf-8");

        const validationErrors = await validatePythonScript(content);
        expect(validationErrors).toEqual([]);

        const ast = parseScript(content);
        if (computesPositions.includes(filename)) {
          expect(ast.errors).not.toEqual([]);
          expect(ast.errors.filter((e) => !e.includes("is not shown"))).toEqual([]);
        } else {
          expect(ast.errors).toEqual([]);
        }
        expect(ast.hasValidGrid).toBe(true);
        expect(ast.grid).not.toBeNull();
      });
    }
  });
});
