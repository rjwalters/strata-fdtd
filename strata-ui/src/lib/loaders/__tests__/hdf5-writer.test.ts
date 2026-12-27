/**
 * Tests for loading HDF5 files written by the Python HDF5ResultWriter.
 *
 * h5wasm is mocked because it needs WebAssembly; the mock reproduces the
 * shapes h5wasm exposes: numeric array attributes come back as typed arrays
 * (integers as BigInt64Array), not plain JavaScript arrays.
 */

import { describe, expect, it, vi } from "vitest";
import { loadHDF5FromBuffer } from "../hdf5";

const h5 = vi.hoisted(() => {
  class MockDataset {
    attrs: Record<string, { value: unknown }> = {};
    constructor(
      public value: unknown = null,
      public shape: number[] | null = null
    ) {}
  }

  class MockGroup {
    attrs: Record<string, { value: unknown }> = {};
    constructor(private members: Record<string, MockDataset | MockGroup> = {}) {}
    keys() {
      return Object.keys(this.members);
    }
    get(name: string) {
      return this.members[name] ?? null;
    }
  }

  let fileRoot: MockGroup | null = null;

  class MockFile {
    constructor(public path: string) {}
    get(path: string) {
      const parts = path.split("/").filter(Boolean);
      let node: MockDataset | MockGroup | null | undefined = fileRoot;
      for (const part of parts) {
        if (!(node instanceof MockGroup)) return null;
        node = node.get(part);
      }
      return node ?? null;
    }
    close() {}
  }

  const files = new Map<string, Uint8Array>();

  return {
    MockDataset,
    MockGroup,
    MockFile,
    files,
    setRoot: (root: MockGroup) => {
      fileRoot = root;
    },
  };
});

vi.mock("h5wasm", () => ({
  ready: Promise.resolve({}),
  FS: {
    writeFile: (path: string, data: Uint8Array) => void h5.files.set(path, data),
    unlink: (path: string) => void h5.files.delete(path),
  },
  Dataset: h5.MockDataset,
  Group: h5.MockGroup,
  File: h5.MockFile,
}));

const { MockDataset, MockGroup } = h5;

function buildWriterLayout() {
  const pressure = new MockDataset(null, [26, 100, 100, 100]);
  const probe = new MockDataset(new Float32Array(626), [626]);
  probe.attrs.position = { value: new BigInt64Array([75n, 50n, 50n]) };
  probe.attrs.units = { value: "Pa" };

  const source = new MockGroup();
  source.attrs.type = { value: "point" };
  source.attrs.position = { value: new Float64Array([25, 50, 50]) };
  source.attrs.frequency = { value: 40000 };

  const grid = new MockGroup();
  grid.attrs.shape = { value: new BigInt64Array([100n, 100n, 100n]) };
  grid.attrs.resolution = { value: 0.001 };
  grid.attrs.extent = { value: new Float64Array([0.1, 0.1, 0.1]) };
  grid.attrs.is_uniform = { value: 1 };

  const simulation = new MockGroup();
  simulation.attrs.timestep = { value: 1.6e-6 };
  simulation.attrs.num_steps = { value: new BigInt64Array([625n]) };
  simulation.attrs.total_time = { value: 0.001 };

  const metadata = new MockGroup();
  metadata.attrs.solver_version = { value: "0.1.0" };

  h5.setRoot(
    new MockGroup({
      metadata,
      grid,
      simulation,
      fields: new MockGroup({ pressure }),
      probes: new MockGroup({ downstream: probe }),
      sources: new MockGroup({ source_0: source }),
    })
  );
  return { probe };
}

describe("loadHDF5FromBuffer with Python writer output", () => {
  it("reads typed-array grid attributes instead of falling back to 10x10x10", async () => {
    buildWriterLayout();
    const data = await loadHDF5FromBuffer(new Uint8Array(8), "basic_pulse.h5");

    expect(data.grid.shape).toEqual([100, 100, 100]);
    expect(data.grid.extent).toEqual([0.1, 0.1, 0.1]);
    expect(data.grid.resolution).toBe(0.001);
    expect(data.grid.isUniform).toBe(true);
  });

  it("counts stored snapshots as frames, not the num_steps attribute", async () => {
    buildWriterLayout();
    const data = await loadHDF5FromBuffer(new Uint8Array(8), "basic_pulse.h5");

    expect(data.numSteps).toBe(26);
    expect(data.simulation.totalTime).toBe(0.001);
  });

  it("converts cell-index probe positions to meters", async () => {
    buildWriterLayout();
    const data = await loadHDF5FromBuffer(new Uint8Array(8), "basic_pulse.h5");

    const probe = data.probes.probes.downstream;
    expect(probe.data.length).toBe(626);
    expect(probe.position[0]).toBeCloseTo(0.0755, 6);
    expect(probe.position[1]).toBeCloseTo(0.0505, 6);
    expect(probe.position[2]).toBeCloseTo(0.0505, 6);
  });

  it("keeps probe positions that are already in meters", async () => {
    const { probe } = buildWriterLayout();
    probe.attrs.position = { value: new Float64Array([0.075, 0.05, 0.05]) };

    const data = await loadHDF5FromBuffer(new Uint8Array(8), "basic_pulse.h5");
    expect(data.probes.probes.downstream.position).toEqual([0.075, 0.05, 0.05]);
  });

  it("converts cell-index source positions to meters", async () => {
    buildWriterLayout();
    const data = await loadHDF5FromBuffer(new Uint8Array(8), "basic_pulse.h5");

    expect(data.sources).toHaveLength(1);
    expect(data.sources[0].type).toBe("point");
    expect(data.sources[0].position[0]).toBeCloseTo(0.0255, 6);
    expect(data.sources[0].position[1]).toBeCloseTo(0.0505, 6);
    expect(data.sources[0].position[2]).toBeCloseTo(0.0505, 6);
    expect(data.sources[0].frequency).toBe(40000);
  });
});
