import { describe, it, expect } from "vitest";
import { evalNumber, getDefaultScript, parseScript } from "../scriptParser";

describe("scriptParser", () => {
  describe("parseGrid", () => {
    it("should parse UniformGrid with strata_fdtd v0.2 import and inline comments", () => {
      const script = `
from strata_fdtd import UniformGrid

grid = UniformGrid(
    shape=(100, 50, 200),  # cells
    resolution=1e-3        # 1 mm
)
      `;

      const result = parseScript(script);

      expect(result.hasValidGrid).toBe(true);
      expect(result.grid).not.toBeNull();
      expect(result.grid?.type).toBe("uniform");
      expect(result.grid?.shape).toEqual([100, 50, 200]);
      expect(result.grid?.resolution).toBe(1e-3);
      expect(result.grid?.extent).toEqual([0.1, 0.05, 0.2]);
    });

    it("should parse UniformGrid with variable assignment", () => {
      const script = `
grid = UniformGrid(shape=(64, 64, 128), resolution=5e-4)
      `;

      const result = parseScript(script);

      expect(result.hasValidGrid).toBe(true);
      expect(result.grid).not.toBeNull();
      expect(result.grid?.shape).toEqual([64, 64, 128]);
      expect(result.grid?.resolution).toBe(5e-4);
    });

    it("should parse inline grid directly from FDTDSolver(shape=..., resolution=...)", () => {
      const script = `
from strata_fdtd import FDTDSolver

solver = FDTDSolver(
    shape=(120, 80, 100),
    resolution=2e-3,
    backend="auto",
)
      `;

      const result = parseScript(script);

      expect(result.hasValidGrid).toBe(true);
      expect(result.grid?.type).toBe("uniform");
      expect(result.grid?.shape).toEqual([120, 80, 100]);
      expect(result.grid?.resolution).toBe(2e-3);
      expect(result.grid?.extent).toEqual([0.24, 0.16, 0.2]);
    });

    it("should parse NonuniformGrid.from_stretch configuration", () => {
      const script = `
from strata_fdtd import NonuniformGrid

grid = NonuniformGrid.from_stretch(
    shape=(100, 100, 200),
    base_resolution=0.5e-3,
    stretch_z=1.02,
    center_fine=True,
)
      `;

      const result = parseScript(script);

      expect(result.hasValidGrid).toBe(true);
      expect(result.grid).not.toBeNull();
      expect(result.grid?.type).toBe("nonuniform");
      expect(result.grid?.shape).toEqual([100, 100, 200]);
      expect(result.grid?.resolution).toBe(0.5e-3);
      expect(result.grid?.extent[0]).toBeCloseTo(0.05, 6);
      expect(result.grid?.extent[1]).toBeCloseTo(0.05, 6);
      expect(result.grid?.extent[2]).toBeGreaterThan(0.3);
      expect(result.errors).toHaveLength(0);
    });

    it("should detect dynamic NonuniformGrid without static shape and return error", () => {
      const script = `
import numpy as np
from strata_fdtd import NonuniformGrid

grid = NonuniformGrid(
    x_coords=np.linspace(0, 0.1, 100),
    y_coords=np.linspace(0, 0.1, 100),
    z_coords=np.geomspace(0.001, 0.2, 200),
)
      `;

      const result = parseScript(script);

      expect(result.hasValidGrid).toBe(false);
      expect(result.grid).toBeNull();
      expect(result.errors).toContain(
        "NonuniformGrid detected but not fully supported in preview yet"
      );
    });

    it("should handle missing grid configuration", () => {
      const script = `
from metamaterial import Scene

scene = Scene()
      `;

      const result = parseScript(script);

      expect(result.hasValidGrid).toBe(false);
      expect(result.grid).toBeNull();
      expect(result.errors).toContain("No valid grid configuration found");
    });

    it("should extract grid extent correctly", () => {
      const script = `
grid = UniformGrid(shape=(200, 100, 50), resolution=2e-3)
      `;

      const result = parseScript(script);

      expect(result.grid?.extent).toEqual([
        200 * 2e-3, // 0.4
        100 * 2e-3, // 0.2
        50 * 2e-3, // 0.1
      ]);
    });
  });

  describe("parseMaterials", () => {
    it("should parse strata_fdtd v0.2 Box and Sphere SDF primitives with materials", () => {
      const script = `
from strata_fdtd import Box, FDTDSolver, Sphere, UniformGrid
from strata_fdtd.geometry import MaterializedGeometry
from strata_fdtd.materials import FIBERGLASS_48, WATER_20C

grid = UniformGrid(shape=(100, 100, 100), resolution=1e-3)
domain = Box(center=(0.05, 0.05, 0.05), size=(0.1, 0.1, 0.1))
absorber = Box(center=(0.03, 0.05, 0.05), size=(0.02, 0.02, 0.02))
droplet = Sphere(center=(0.07, 0.05, 0.05), radius=0.01)

mat_geo = MaterializedGeometry(domain)
mat_geo.set_material(absorber, FIBERGLASS_48)
mat_geo.set_material(droplet, WATER_20C)

solver = FDTDSolver(grid=grid)
solver.set_geometry(mat_geo)
      `;

      const result = parseScript(script);

      // Should ignore outer domain Box wrapped by MaterializedGeometry and extract absorber + droplet
      expect(result.materials).toHaveLength(2);
      expect(result.materials[0]).toEqual({
        id: "rect-0",
        type: "rectangle",
        center: [0.03, 0.05, 0.05],
        size: [0.02, 0.02, 0.02],
        material: "fiberglass_48",
      });
      expect(result.materials[1]).toEqual({
        id: "sphere-0",
        type: "sphere",
        center: [0.07, 0.05, 0.05],
        radius: 0.01,
        material: "water_20c",
      });
    });

    it("should still parse legacy Scene rectangle definitions", () => {
      const script = `
grid = UniformGrid(shape=(100, 100, 100), resolution=1e-3)
scene = Scene(grid)

scene.add_rectangle(
    center=(0.05, 0.05, 0.05),
    size=(0.02, 0.02, 0.02),
    material="pzt5"
)
      `;

      const result = parseScript(script);

      expect(result.materials).toHaveLength(1);
      expect(result.materials[0]).toEqual({
        id: "rect-0",
        type: "rectangle",
        center: [0.05, 0.05, 0.05],
        size: [0.02, 0.02, 0.02],
        material: "pzt5",
      });
    });

    it("should still parse legacy Scene sphere definitions", () => {
      const script = `
scene.add_sphere(
    center=(0.03, 0.04, 0.05),
    radius=0.01,
    material="water"
)
      `;

      const result = parseScript(script);

      expect(result.materials).toHaveLength(1);
      expect(result.materials[0]).toEqual({
        id: "sphere-0",
        type: "sphere",
        center: [0.03, 0.04, 0.05],
        radius: 0.01,
        material: "water",
      });
    });

    it("should handle multiple materials and generate unique IDs", () => {
      const script = `
scene.add_rectangle(center=(0.05, 0.05, 0.05), size=(0.01, 0.01, 0.01), material="pzt5")
scene.add_rectangle(center=(0.06, 0.06, 0.06), size=(0.01, 0.01, 0.01), material="pzt5")
scene.add_sphere(center=(0.07, 0.07, 0.07), radius=0.005, material="water")
scene.add_sphere(center=(0.08, 0.08, 0.08), radius=0.005, material="water")
      `;

      const result = parseScript(script);

      expect(result.materials).toHaveLength(4);
      expect(result.materials[0].id).toBe("rect-0");
      expect(result.materials[1].id).toBe("rect-1");
      expect(result.materials[2].id).toBe("sphere-0");
      expect(result.materials[3].id).toBe("sphere-1");
    });
  });

  describe("parseSources", () => {
    it("should parse strata_fdtd v0.2 GaussianPulse with position-first kwargs and extra options", () => {
      const script = `
source = GaussianPulse(
    position=(0.025, 0.05, 0.05),
    frequency=40e3,
    amplitude=1000.0,
)
solver.add_source(source)
      `;

      const result = parseScript(script);

      expect(result.sources).toHaveLength(1);
      expect(result.sources[0]).toEqual({
        id: "source-0",
        type: "GaussianPulse",
        position: [0.025, 0.05, 0.05],
        frequency: 40e3,
        amplitude: 1000.0,
      });
    });

    it("should parse GaussianPulse sources with legacy frequency-first order", () => {
      const script = `
scene.add_source(
    GaussianPulse(
        frequency=40e3,
        position=(0.025, 0.05, 0.05)
    )
)
      `;

      const result = parseScript(script);

      expect(result.sources).toHaveLength(1);
      expect(result.sources[0]).toEqual({
        id: "source-0",
        type: "GaussianPulse",
        position: [0.025, 0.05, 0.05],
        frequency: 40e3,
      });
    });

    it("should parse CircularMembraneSource without duplicating its carrier GaussianPulse", () => {
      const script = `
waveform = GaussianPulse(position=(0, 0, 0), frequency=300e3, amplitude=5000.0)
solver.add_source(
    CircularMembraneSource(
        center=(0.0375, 0.0375, 0.02),
        radius=0.005,
        normal_axis="z",
        waveform=waveform,
    )
)
      `;

      const result = parseScript(script);

      expect(result.sources).toHaveLength(1);
      expect(result.sources[0]).toEqual({
        id: "source-0",
        type: "CircularMembraneSource",
        position: [0.0375, 0.0375, 0.02],
        frequency: 300e3,
      });
    });

    it("should parse ContinuousWave sources", () => {
      const script = `
scene.add_source(
    ContinuousWave(
        frequency=50e3,
        position=(0.01, 0.02, 0.03),
        amplitude=1.5
    )
)
      `;

      const result = parseScript(script);

      expect(result.sources).toHaveLength(1);
      expect(result.sources[0]).toEqual({
        id: "source-0",
        type: "ContinuousWave",
        position: [0.01, 0.02, 0.03],
        frequency: 50e3,
        amplitude: 1.5,
      });
    });

    it("should parse ContinuousWave without amplitude", () => {
      const script = `
scene.add_source(
    ContinuousWave(
        frequency=60e3,
        position=(0.01, 0.02, 0.03)
    )
)
      `;

      const result = parseScript(script);

      expect(result.sources).toHaveLength(1);
      expect(result.sources[0].amplitude).toBeUndefined();
    });

    it("should handle multiple sources", () => {
      const script = `
solver.add_source(GaussianPulse(position=(0.01, 0.02, 0.03), frequency=40e3))
scene.add_source(ContinuousWave(frequency=50e3, position=(0.04, 0.05, 0.06), amplitude=2.0))
      `;

      const result = parseScript(script);

      expect(result.sources).toHaveLength(2);
      expect(result.sources[0].id).toBe("source-0");
      expect(result.sources[1].id).toBe("source-1");
    });
  });

  describe("parseProbes", () => {
    it("should parse strata_fdtd v0.2 solver.add_probe('name', position=(...))", () => {
      const script = `
solver.add_probe("receiver", position=(0.075, 0.05, 0.05))
solver.add_probe("center", (0.05, 0.05, 0.05))
      `;

      const result = parseScript(script);

      expect(result.probes).toHaveLength(2);
      expect(result.probes[0]).toEqual({
        id: "probe-0",
        position: [0.075, 0.05, 0.05],
        name: "receiver",
      });
      expect(result.probes[1]).toEqual({
        id: "probe-1",
        position: [0.05, 0.05, 0.05],
        name: "center",
      });
    });

    it("should parse legacy probes with and without names", () => {
      const script = `
scene.add_probe(position=(0.01, 0.02, 0.03), name="probe1")
scene.add_probe(position=(0.04, 0.05, 0.06), name="probe2")
scene.add_probe(position=(0.07, 0.08, 0.09))
      `;

      const result = parseScript(script);

      expect(result.probes).toHaveLength(3);
      expect(result.probes[0].id).toBe("probe-0");
      expect(result.probes[0].name).toBe("probe1");
      expect(result.probes[1].id).toBe("probe-1");
      expect(result.probes[2].id).toBe("probe-2");
      expect(result.probes[2].name).toBeUndefined();
    });

    it("should extract scientific-notation positions correctly", () => {
      const script = `
solver.add_probe("probe1", position=(1.23e-2, 4.56e-3, 7.89e-4))
      `;

      const result = parseScript(script);

      expect(result.probes[0].position).toEqual([1.23e-2, 4.56e-3, 7.89e-4]);
    });
  });

  describe("parseBoundaries", () => {
    it("should parse PML and RigidBoundary calls", () => {
      const script = `
from strata_fdtd import FDTDSolver, PML, RigidBoundary

solver = FDTDSolver(shape=(100, 100, 100), resolution=1e-3)
solver.add_boundary(PML(depth=12, axis="z"))
solver.add_boundary(RigidBoundary())
      `;

      const result = parseScript(script);

      expect(result.boundaries).toHaveLength(2);
      expect(result.boundaries?.[0]).toEqual({
        id: "boundary-0",
        type: "PML",
        depth: 12,
        axis: "z",
      });
      expect(result.boundaries?.[1]).toEqual({
        id: "boundary-1",
        type: "RigidBoundary",
      });
    });
  });

  describe("Error Handling", () => {
    it("should handle malformed input gracefully", () => {
      const script = "this is not valid python code @#$%";

      const result = parseScript(script);

      expect(result.errors.length).toBeGreaterThan(0);
    });

    it("should report unsupported NonuniformGrid constructor forms", () => {
      const script = `
from strata_fdtd import NonuniformGrid

grid = NonuniformGrid.from_regions(
    x_regions=[(0, 0.05, 2e-3), (0.05, 0.1, 1e-3)]
)
      `;

      const result = parseScript(script);

      expect(result.errors).toContain(
        "NonuniformGrid detected but not fully supported in preview yet"
      );
    });
  });

  describe("Complete Script Parsing & getDefaultScript()", () => {
    it("should emit valid strata_fdtd v0.2 Python from getDefaultScript() and parse it cleanly", () => {
      const defaultScript = getDefaultScript();

      expect(defaultScript).toContain("from strata_fdtd import");
      expect(defaultScript).not.toContain("metamaterial");
      expect(defaultScript).not.toContain("Scene");
      expect(defaultScript).toContain("FDTDSolver");
      expect(defaultScript).toContain("PML(depth=10)");

      const result = parseScript(defaultScript);

      expect(result.hasValidGrid).toBe(true);
      expect(result.grid?.shape).toEqual([100, 100, 100]);
      expect(result.materials).toHaveLength(1);
      expect(result.sources).toHaveLength(1);
      expect(result.probes).toHaveLength(1);
      expect(result.boundaries).toHaveLength(1);
      expect(result.errors).toHaveLength(0);
    });

    it("should still parse a legacy Scene simulation script for backward compatibility", () => {
      const script = `
from metamaterial import UniformGrid, Scene, GaussianPulse

grid = UniformGrid(
    shape=(100, 100, 100),
    resolution=1e-3
)

scene = Scene(grid)

scene.add_rectangle(
    center=(0.05, 0.05, 0.05),
    size=(0.02, 0.02, 0.02),
    material="pzt5"
)

scene.add_sphere(
    center=(0.07, 0.07, 0.07),
    radius=0.01,
    material="water"
)

scene.add_source(
    GaussianPulse(
        frequency=40e3,
        position=(0.025, 0.05, 0.05)
    )
)

scene.add_probe(
    position=(0.075, 0.05, 0.05),
    name="receiver"
)
      `;

      const result = parseScript(script);

      expect(result.hasValidGrid).toBe(true);
      expect(result.grid).not.toBeNull();
      expect(result.materials).toHaveLength(2);
      expect(result.sources).toHaveLength(1);
      expect(result.probes).toHaveLength(1);
      expect(result.errors).toHaveLength(0);
    });
  });

  describe("numbers", () => {
    it.each([
      ["0.1/100", 0.001, false],
      ["40_000", 40000, true],
      ["-2**2", -4, true],
      ["2**-1", 0.5, false],
      ["(1 + 2) * 3 // 2", 4, true],
      [".5e-3", 0.0005, false],
    ])("evaluates %s", (expr, value, isInt) => {
      const result = evalNumber(expr);
      expect(result?.value).toBeCloseTo(value, 12);
      expect(result?.isInt).toBe(isInt);
    });

    it.each(["dx", "2*dx", "1 2", "1/0", "", "(1", "1e3x", "0x10"])("does not guess %s", (expr) => {
      expect(evalNumber(expr)).toBeUndefined();
    });

    it("reads arithmetic and digit separators in a script", () => {
      const ast = parseScript(`
grid = UniformGrid(shape=(100, 100, 100), resolution=0.1/100)
solver.add_source(GaussianPulse(position=(0.05, 0.05, 0.05), frequency=40_000))
`);
      expect(ast.grid?.resolution).toBeCloseTo(0.001, 12);
      expect(ast.sources[0].frequency).toBe(40000);
      expect(ast.errors).toEqual([]);
    });
  });

  it("places integer probe positions on a nonuniform grid at the cell center", () => {
    const ast = parseScript(`
grid = NonuniformGrid.from_stretch(shape=(50, 50, 50), base_resolution=1e-3, stretch_x=1.05)
solver.add_probe("p", position=(25, 25, 25))
`);
    // NonuniformGrid.from_stretch(...).x_coords[25] and .y_coords[25] in Python
    expect(ast.probes[0].position[0]).toBeCloseTo(0.05033964878984458, 9);
    expect(ast.probes[0].position[1]).toBeCloseTo(0.0255, 9);
  });

  it("says so when a position cannot be read", () => {
    const ast = parseScript(`grid = UniformGrid(shape=(10, 10, 10), resolution=1e-3)
solver.add_probe("p", position=(x, 0.005, 0.005))`);
    expect(ast.probes).toEqual([]);
    expect(ast.errors).toHaveLength(1);
    expect(ast.errors[0]).toContain("Probe on line 2 is not shown");
  });
});
