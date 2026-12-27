# Viewer Mode Guide

Viewer Mode is a web-based 3D visualization tool for exploring FDTD simulation results. It provides interactive playback, probe analysis, and export capabilities.

## Overview

Viewer Mode helps you:
- **Visualize pressure fields** in 3D or on 2D slices with a diverging colormap
- **Animate wave propagation** with playback controls
- **Analyze probe data** with time series and FFT plots
- **Explore geometry** with material boundary overlays
- **Export results** as screenshots, GIF animations, or data files

## Getting Started

### Installation

The viewer is the `strata-web` package of the pnpm workspace. From the repository root:

```bash
# Install workspace dependencies (requires pnpm; approve the esbuild build
# script if pnpm reports ignored build scripts)
pnpm install

# Build the shared UI library that strata-web imports
pnpm --filter @strata/ui build

# Start the development server
pnpm --filter strata-web dev
```

The web app is then available at **http://localhost:5173**. The examples gallery is served at the root, the viewer at **http://localhost:5173/viewer**.

### Loading Simulation Results

#### Method 1: Upload HDF5 File

1. Run your simulation to generate an HDF5 file with pressure snapshots, for example:

   ```bash
   fdtd-compute examples/basic_pulse.py --snapshot-interval 25 --output basic_pulse.h5
   ```

2. Open http://localhost:5173/viewer in your browser
3. Drop the file on the upload area or click **browse files**
4. Wait for the file to be parsed (progress is shown on the upload screen)

![The viewer's upload screen: a drop zone for HDF5 files, a "Load from URL" link and a "Simple Pulse" sample button](images/viewer-upload-screen.png)

#### Method 2: Load from URL or Sample

Click **Load from URL** on the upload screen and paste the address of an `.h5` file served over HTTP, or click **Simple Pulse** to load the bundled sample (`strata-web/public/samples/simple-pulse.h5`, about 0.7 MB).

Snapshots are what the viewer animates. A file written without `snapshot_interval` (or `--snapshot-interval`) contains only probe data, and the 3D and slice views stay empty.

## Interface Overview

![The web viewer with basic_pulse.h5 loaded: the pressure field as a point cloud in the 3D view, playback controls and the probe time series below, and the settings sidebar on the left](images/viewer-3d-pressure-field.png)

The viewer has three regions:

- **Sidebar (left)**: the simulation summary (grid, frames, resolution, duration) and the controls, grouped into panels: **View Mode** (3D or Slice), **Boundary Display**, **Voxel Display**, **Threshold**, **Display Fill**, **Playback**, **View Options**, **Probes**, **Sources**, **Performance** and **Export**.
- **Main view**: the 3D pressure field or a 2D slice. Rotate with left-drag, pan with right-drag and zoom with the scroll wheel.
- **Bottom panel**: the transport buttons (jump to start, previous frame, play/pause, next frame, jump to end), the frame scrubber with a frame counter and time readout, and the probe plots, switched with the **Time Series**, **Spectrum** and **Coherence** tabs.

## Playback Controls

### Play/Pause

- **▶ Play**: Start animation (advances one frame per render)
- **❚❚ Pause**: Stop animation
- **Spacebar**: Toggle play/pause (keyboard shortcut)

### Frame Navigation

- **◄◄ First**: Jump to frame 0
- **◄ Previous**: Go back one frame (or **Left Arrow**)
- **▶ Next**: Advance one frame (or **Right Arrow**)
- **▶▶ Last**: Jump to final frame

### Scrubber

Drag the slider to jump to any frame:
- Click to jump
- Drag for continuous scrubbing
- Displays current frame number and total

### Loop Mode

- **☑ Loop**: Auto-restart when reaching the end
- **☐ No Loop**: Stop at final frame

### Playback Speed

Adjust animation speed from 0.25x to 4x:
- **0.25x**: Slow motion (4× slower than real-time)
- **0.5x**: Half speed
- **1.0x**: Real-time (default)
- **2.0x**: Double speed
- **4.0x**: Fast forward

**Note**: "Real-time" means one frame per render cycle (~60 FPS if simulation timesteps allow).

## 3D Visualization

The 3D view draws the pressure field as a cloud of colored points, one per (downsampled) voxel, using a diverging colormap: red for compression, blue for rarefaction and white near zero pressure.

The pressure field is **not drawn until you select it**: under **Voxel Display → Geometry**, click **Points**. The default, **Hidden**, shows an empty domain. Raise **Threshold** to hide voxels below a fraction of the peak pressure so that the wavefront stands out (the capture below uses 15%).

![3D pressure field of basic_pulse.h5 at step 100 with Threshold 15%: the wavefront expands from the source (left) towards the probe (right) and reflects off the rigid domain walls](images/viewer-3d-pressure-field.png)

### Camera Controls

**Mouse:**
- **Left-drag**: Rotate camera around scene
- **Right-drag** (or **Ctrl+Left-drag**): Pan camera
- **Scroll**: Zoom in/out
- **Double-click**: Reset camera to default view

**Keyboard:**
- **R**: Reset camera
- **F**: Frame all (zoom to fit)

### Colormaps

The viewer always renders pressure with the **diverging** colormap shown above. The store also defines `magnitude` and `viridis`, but the web viewer has no control that selects them yet, so the descriptions below apply to those colormaps only once a selector is added:


#### 1. Diverging (Red-Blue)
**Best for**: Bipolar pressure fields (positive and negative pressure)

- **Blue**: Negative pressure (rarefaction)
- **White**: Zero pressure
- **Red**: Positive pressure (compression)

**Example**: Visualizing sinusoidal waves, reflections, interference

#### 2. Magnitude
**Best for**: Absolute pressure magnitude (ignores sign)

- **Dark**: Low magnitude
- **Bright**: High magnitude

**Example**: Visualizing wave amplitude, energy distribution

#### 3. Viridis (Perceptually Uniform)
**Best for**: Grayscale-safe visualization, accessibility

- **Purple**: Low values
- **Green**: Medium values
- **Yellow**: High values

**Example**: Publications, colorblind-friendly displays

### Threshold Control

Filter out low-amplitude voxels to reduce visual clutter:

- **0.0**: Show all voxels (default)
- **0.1**: Hide voxels with pressure < 10% of max
- **0.5**: Only show voxels with pressure > 50% of max
- **1.0**: Only show maximum pressure voxels

**Use case**: Highlighting wave fronts, reducing noise

### Display Fill Control

Randomly hide a fraction of voxels to see interior structure:

- **0.0**: Show every voxel (dense, opaque)
- **0.3**: Show 30% of voxels (default, balanced)
- **0.5**: Show 50% of voxels
- **1.0**: Show all voxels (same as 0.0)

**Use case**: Seeing through pressure field to geometry inside

## Geometry Display

Visualize material boundaries (if available in results):

### Voxel Geometry Modes

#### 1. Point
Show geometry as individual voxels (fastest):
- **Pro**: Fast rendering, low memory
- **Con**: Sparse appearance

#### 2. Mesh (Recommended)
Show geometry as connected mesh:
- **Pro**: Solid appearance, clear boundaries
- **Con**: Slightly slower than points

#### 3. Hidden
Don't show geometry (only pressure field):
- **Pro**: Fastest, focus on pressure
- **Con**: No context for material locations

### Material Colors

- **Air**: Transparent (not shown)
- **Solid materials**: Semi-transparent colored volumes
  - PZT: Orange
  - Water: Blue
  - Aluminum: Gray
  - Custom: Auto-assigned colors

## Slice Planes

View 2D cross-sections of the 3D pressure field. Switch to **Slice** under **View Mode**; the **Slice View** panel then lets you pick the axis and drag the plane through the domain.

![Slice view of basic_pulse.h5: the XZ plane through the source and probe (Y = 5.0 cm) at step 100, with the pressure range and slice position shown in the top-left corner](images/viewer-slice-view.png)


### Slice Orientations

- **XY**: Horizontal slice (top-down view)
- **XZ**: Vertical slice (side view, Y-axis)
- **YZ**: Vertical slice (side view, X-axis)
- **None**: Show full 3D volume (default)

### Slice Position

Drag slider to move slice plane through the volume:
- **Min**: One edge of domain
- **Max**: Opposite edge of domain

**Use case**: Examining cross-sections, finding symmetry planes, debugging geometry

## Probe Analysis

Analyze pressure measurements at probe locations. The plots live in the bottom panel, below the playback controls.

![Bottom panel with the Time Series tab active: the pressure recorded by the downstream probe of basic_pulse.h5 over the full 1 ms run](images/viewer-probe-time-series.png)

![Bottom panel with the Spectrum tab active: the magnitude spectrum of the same probe, with the probe name shown next to the tabs](images/viewer-probe-spectrum.png)


### Selecting a Probe

Use the **Selected** dropdown to choose a probe by name:
- Probes are named in the simulation script
- Example names: `"upstream"`, `"downstream"`, `"cavity"`

### Time Series Plot

**Left panel**: Pressure vs. time

**Features:**
- **Vertical line**: Current playback time
- **Zoom**: Click and drag to zoom into region
- **Reset zoom**: Double-click plot
- **Pan**: Shift+drag

**Interpretation:**
- **Arrival time**: When does the pulse reach the probe?
- **Amplitude**: Peak pressure value
- **Decay**: How does pressure decrease over time?
- **Reflections**: Secondary peaks indicate reflections

**Example observations** (from the `basic_pulse` capture above, 100 mm cube with rigid walls, probe 50 mm from the source):
- The first arrival is the small bump at about 150 µs (step 93): 50 mm at 343 m/s takes about 146 µs
- The direct arrival is weak; the larger peaks after about 350 µs are reflections from the domain walls
- The signal is still ringing when the 1 ms run ends

### FFT Spectrum Plot

**Right panel**: Frequency content

**Features:**
- **X-axis**: Frequency (Hz or kHz)
- **Y-axis**: Magnitude (linear or log scale)
- **Peak markers**: Identify dominant frequencies

**Interpretation:**
- **Peak frequency**: Should match source frequency
- **Harmonics**: Integer multiples of fundamental
- **Bandwidth**: Spread of energy across frequencies

**Example observations** (same `basic_pulse` run):
- The spectrum peaks near 80 kHz; the source is a 40 kHz Gaussian pulse with an 80 kHz bandwidth, so its energy is spread over a wide band rather than concentrated at the center frequency
- The many smaller peaks are the wall reflections seen in the time series
- The spectrum drops to zero at the Nyquist frequency (1 / 2 dt, about 313 kHz for this run)

### Export Probe Data

Expand **Data** in the **Export** panel and click **Probe Data (CSV)** to download one row per sample with a column per probe:

```csv
time,downstream
0.000000000,-0.000000123
0.000001599,0.000000456
...
```

## Export Capabilities

The **Export** panel at the bottom of the sidebar has three sections: **Screenshot**, **Animation** and **Data**. Each section expands when clicked.

![The Export panel with the Screenshot section expanded: resolution choices 1x, 2x and 4x above an Export PNG button, with the collapsed Animation and Data sections below](images/viewer-export-panel.png)

### Screenshots

Capture the current view as a PNG image:

1. Navigate to the desired frame and angle
2. Expand **Screenshot** in the **Export** panel
3. Choose the resolution:
    - **1x**: current browser resolution
    - **2x**: double resolution (high quality)
    - **4x**: quadruple resolution (publication quality)
4. Click **Export PNG**

**Output**: a PNG file of the 3D or slice canvas.

### Animation

Export a frame range as a GIF or as a sequence of PNG files packed into a ZIP archive:

1. Expand **Animation**
2. Pick the **Format** (`png-sequence` or `gif`), the **Resolution** (1x or 2x), the **FPS** (5, 10, 15 or 30) and the **Frame Range**
3. Click **Export ZIP** or **Export GIF** and wait for the frames to render and encode

**Performance:** small grids (<100³) take seconds; large grids (>200³) can take minutes. Reduce the frame rate or the resolution to speed things up.

In slice mode an extra **Slice Animation** section exports a time animation at a fixed slice position, or a sweep of the slice position at a fixed timestep.

### Data Export

The **Data** section exports the numbers behind the plots:

- **Current Frame (CSV)**: the pressure field of the frame on screen as a grid
- **Probe Data (CSV)**: the probe time series for external analysis (Excel, Python, MATLAB)
- **View State (JSON)**: the current frame and view options, for reproducibility

## URL State Sharing

Viewer state is encoded in URL for easy sharing and bookmarking.

**Example URL:**
```
http://localhost:5173/?data=demos/organ-pipes&frame=42&speed=2&cmap=diverging&thresh=0.1&geom=mesh&probes=upstream,cavity
```

**Parameters:**
| Parameter | Description | Example |
|-----------|-------------|---------|
| `data` | Path to simulation data | `demos/organ-pipes` |
| `frame` | Current frame index | `42` |
| `speed` | Playback speed | `2` (2x) |
| `cmap` | Colormap | `diverging`, `magnitude`, `viridis` |
| `thresh` | Pressure threshold | `0.1` (10%) |
| `geom` | Geometry mode | `point`, `mesh`, `hidden` |
| `probes` | Selected probes | `upstream,cavity` |

**Use cases:**
- Share specific view with collaborators
- Bookmark interesting frames
- Embed in documentation or presentations

## Performance Optimization

The visualizer includes adaptive performance features:

### Automatic Downsampling

For large grids (>200³), the visualizer automatically reduces voxel count:

**Target**: ~262,000 voxels (configurable)

**Method**: Skip voxels uniformly to reduce density

**Example**:
- 300³ grid = 27M voxels → downsample to ~260k voxels
- Reduction: ~100x fewer voxels
- Visual impact: Slight reduction in detail, much faster rendering

**Override**: Use `--no-downsample` in benchmark mode to disable.

### Display Fill

Reduce visual density without changing data:
- Randomly hide voxels for "x-ray" view
- Adjustable from 0% to 100% fill
- No performance impact on rendering

### Reduce Frame Rate

If experiencing lag:
- Lower playback speed to 0.5x or 0.25x
- Skip frames manually using ▶ Next button
- Close other browser tabs to free resources

## Troubleshooting

### Slow Performance

**Symptoms**: Laggy rotation, low FPS, stuttering playback

**Solutions:**
1. **Reduce threshold**: Hide low-amplitude voxels (threshold 0.2+)
2. **Reduce display fill**: Show only 20-30% of voxels
3. **Use Point geometry**: Faster than Mesh mode
4. **Close other tabs**: Free up GPU/RAM
5. **Reduce grid size**: Re-run simulation with coarser resolution
6. **Use a more powerful GPU**: Integrated graphics may struggle with large grids

**Performance targets:**
| Grid Size | Target FPS | Notes |
|-----------|------------|-------|
| 100³      | 30+ FPS    | Smooth on most hardware |
| 150³      | 15+ FPS    | Acceptable playback |
| 200³      | 10 FPS     | Use downsampling |

### Upload Fails

**Symptoms**: "Failed to load results" error after upload

**Solutions:**
1. **Check file format**: Must be HDF5 (`.h5` or `.hdf5`)
2. **Check file size**: Browser upload limit is ~2GB
3. **Check file structure**: Must contain required datasets (see HDF5 format)
4. **Re-run simulation**: File may be corrupted
5. **Use local file server**: For very large files, use URL loading instead

### Probes Not Showing

**Symptoms**: Probe dropdown is empty or probe plots are blank

**Solutions:**
1. **Check script**: Ensure probes were added with `scene.add_probe(...)`
2. **Check names**: Probes must have names: `scene.add_probe(..., name="probe1")`
3. **Re-run simulation**: Old results may not include probe data
4. **Check HDF5 file**: Verify `/probes/` group exists with `h5dump results.h5`

### Geometry Not Visible

**Symptoms**: Material boundaries don't appear

**Solutions:**
1. **Check geometry mode**: Ensure not set to "Hidden"
2. **Check simulation**: Materials must be added in script
3. **Adjust camera**: May need to rotate to see geometry
4. **Check transparency**: Geometry is semi-transparent, may be hard to see

## Advanced Features

### Flow Particles (Future)

Animate acoustic velocity fields with particle traces:
- Particles follow velocity field
- Visualize acoustic streaming
- Adjustable particle count and lifetime

**Status**: Planned feature (not yet implemented)

### Spectrogram View (Future)

Time-frequency analysis of probe data:
- STFT (Short-Time Fourier Transform)
- Adjustable window size
- Colormap for magnitude

**Status**: Planned feature (not yet implemented)

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| **Spacebar** | Play/Pause |
| **Left Arrow** | Previous frame |
| **Right Arrow** | Next frame |
| **Home** | First frame |
| **End** | Last frame |
| **R** | Reset camera |
| **F** | Frame all (fit to view) |
| **1** | Diverging colormap |
| **2** | Magnitude colormap |
| **3** | Viridis colormap |

## Further Reading

- **[Getting Started Guide](getting-started.md)** - Your first simulation
- **[Builder Mode Guide](builder-guide.md)** - Visual script editor
- **[CLI Reference](cli-reference.md)** - Command-line simulation tool
- **[API Reference](api-reference.md)** - Python API
- **[Troubleshooting](troubleshooting.md)** - Common problems

## Developer Information

For technical details about the visualizer implementation:

- **Source**: `strata-web/src/` (viewer page) and `strata-ui/src/` (3D renderer, slice renderer, plots, HDF5 loader)
- **Tests**: `pnpm --filter strata-ui test` and `pnpm --filter strata-web test`

