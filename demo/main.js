// Run the Gale examples in WebGPU. Generate the WGSL files in `demo/generated/` with
// `cargo run --example link_demo` before serving the page.

const canvas = document.querySelector('#view');
const controls = document.querySelector('#controls');
const message = document.querySelector('#message');

// Each effect updates one buffer. Set `entry` to the compute entry point and `stride` to the
// size in bytes of one array element. For effects drawn directly, `binding` selects the buffer
// in `draw.wesl`.
//
// Set `count` to the number of elements and `perGroup` to the number updated by one workgroup.
// Draw one instance per visible effect element. Effects with `scratch` need the WGSL feature
// `unrestricted_pointer_parameters` to share workgroup memory.
//
// `stepReads` and `drawReads` map other effects to the binding numbers used to read their
// buffers during simulation and drawing. Update order matters. The tree reads the previous
// rope positions, then the swing reads the new limb position. Set `control` to the name of the
// effect's switch if it differs from the name of the effect.
//
// The grass draw call uses the meadow grid for distant blades. The meadow needs no separate
// draw call. Set its count to the width times the height in `meadow_size` in `meadow.wesl`.
const EFFECTS = {
  meadow: { entry: 'step_meadow', stride: 24, count: () => 96 * 96, perGroup: 64 },
  grass: { entry: 'step_grass', stride: 16, binding: 1, drawReads: { meadow: 12 }, count: () => Number(controls.blades.value), perGroup: 64, vertices: 7 },
  leaves: { entry: 'step_leaves', stride: 48, binding: 2, count: () => 4000, perGroup: 64, vertices: 6 },
  smoke_trail: { entry: 'step_smoke', control: 'campfire', stride: 16, binding: 18, count: () => 3 * 64, perGroup: 64, vertices: 8 * 8 * 6 },
  embers: { entry: 'step_embers', control: 'campfire', stride: 32, binding: 3, count: () => 120, perGroup: 64, vertices: 6 },
  rain: { entry: 'step_rain', stride: 32, binding: 4, count: () => 20000, perGroup: 64, vertices: 6 },
  hair: { entry: 'step_hair', stride: 32, binding: 6, count: () => 1500 * 12, perGroup: 64 * 12, vertices: 6 },
  ferns: { entry: 'step_ferns', stride: 32, binding: 7, count: () => 80 * 9, perGroup: 64, vertices: 48 },
  tree: { entry: 'step_tree', stride: 64, binding: 8, stepReads: { swing: 2 }, count: () => 64, perGroup: 64, vertices: 151 * 6, scratch: true },
  swing: { entry: 'step_swing', control: 'tree', stride: 32, binding: 5, stepReads: { tree: 2 }, count: () => 32, perGroup: 32, vertices: 97 * 6, scratch: true },
  flag: { entry: 'step_flag', stride: 32, binding: 9, count: () => 32 * 16, perGroup: 512, vertices: 6, scratch: true },
};

// Run pond, snow and mist at a fixed step length. The mist has no mesh, because `volume.wesl` draws it. For each step, dispatch the entry points in
// `passes` in order, including repeated passes. Each pass reads one buffer and writes the
// other, then swaps their roles. Match `size` to the stored grid dimensions in the shader.
const GRIDS = {
  pond: { passes: ['step_pond'], stride: 12, binding: 10, size: [128, 128], vertices: 127 * 127 * 6 },
  snow: { passes: ['press_snow', 'spread_snow', 'spread_snow'], stride: 20, binding: 11, size: [160, 160], vertices: 201 * 161 * 6 },
  mist: { passes: ['step_mist'], stride: 16, size: [160, 160] },
};
const GRID_DT = 1 / 120;
const GRID_STEP_BYTES = 32;

// Describe the entire snow patch here. Match `snow_spacing`, `snow_first` and `snow_size` in
// `snow.wesl`. The smaller storage window uses `GRIDS.snow.size`.
const SNOW = { spacing: 0.04, first: [30, -40], size: [200, 160] };

// Each entry maps grid names to binding numbers in the effect's compute shader. All these
// effects read snow through `obstacles.wesl`. Only leaves also read the water grid.
const GRID_READERS = { leaves: { pond: 2, snow: 11 }, smoke_trail: { snow: 11 }, embers: { snow: 11 }, rain: { snow: 11 } };

// Set `count` to the product of the three dimensions in `rock_grid_size` and match the
// read binding in `rock.wesl`. Match `vertices` to the mesh in `rock_vertex` in `draw.wesl`.
// List effects that sample the rock during simulation in `steps` and those that sample it
// while drawing in `drawings`.
const ROCK = {
  count: 33 ** 3,
  binding: 13,
  vertices: 48 * 24 * 6,
  steps: ['grass', 'leaves', 'smoke_trail', 'embers', 'rain', 'ferns'],
  drawings: ['grass', 'ferns'],
};

// Set `bytes` to the size of `Campfire` in `campfire.wesl` and match its binding. Match
// `vertices` and `parts` to `campfire_vertex` in `draw.wesl`. List the effects that read the fire
// during simulation in `steps`. All drawings read it for the firelight.
const CAMPFIRE = { bytes: 64, binding: 14, vertices: 8 * 5 * 6, parts: 9 + 34 + 10,steps: ['leaves', 'smoke_trail', 'embers'] };

const SCRATCH_FEATURE = 'unrestricted_pointer_parameters';
const SCENE_BYTES = 256;

// Match `mist_speed` in `mist.wesl`, and the binding of the mist cells in `volume.wesl`.
const MIST_SPEED = 0.35;
const MIST_BINDING = 19;

// Match `day_sky` and `night_sky` in `lighting.wesl`.
const DAY_SKY = [0.60, 0.72, 0.82];
const NIGHT_SKY = [0.035, 0.050, 0.095];
const SAMPLES = 4;
const MAX_FRAME_DT = 1 / 30;

function fail(text) {
  message.textContent = text;
  throw new Error(text);
}

async function loadShader(device, name) {
  const response = await fetch(`generated/${name}.wgsl`);
  if (!response.ok) fail(`generated/${name}.wgsl is missing. Run: cargo run --example link_demo`);
  const module = device.createShaderModule({ label: name, code: await response.text() });
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
  if (errors.length) fail(`${name}.wgsl:${errors[0].lineNum}: ${errors[0].message}`);
  return module;
}

// Load the workgroup size and shared memory size for each effect that needs them.
async function loadConstants() {
  const response = await fetch('generated/constants.json');
  if (!response.ok) fail('generated/constants.json is missing. Run: cargo run --example link_demo');
  return response.json();
}

// Store matrices by column to match WGSL. Map the near and far planes to WebGPU depths
// 0 and 1.
function perspective(fovY, aspect, near, far) {
  const f = 1 / Math.tan(fovY / 2);
  return [f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, far / (near - far), -1, 0, 0, (near * far) / (near - far), 0];
}

const sub = (a, b) => a.map((x, i) => x - b[i]);
const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => a.map((x) => x / Math.hypot(...a));

function lookAt(eye, target) {
  const back = unit(sub(eye, target));
  const right = unit(cross([0, 1, 0], back));
  const up = cross(back, right);
  return {
    right,
    up,
    back,
    matrix: [
      right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0,
      -dot(right, eye), -dot(up, eye), -dot(back, eye), 1,
    ],
  };
}

function multiply(a, b) {
  const out = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) out[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
  return out;
}

// Time the physics and drawing passes separately. Read timestamps asynchronously so
// results can arrive a few frames later.
class GpuTimer {
  constructor(device) {
    this.queries = device.createQuerySet({ type: 'timestamp', count: 4 });
    this.resolved = device.createBuffer({ size: 32, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.readback = device.createBuffer({ size: 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.samples = { physics: [], drawing: [] };
    this.idle = true;
  }

  writes(first) {
    return { querySet: this.queries, beginningOfPassWriteIndex: first, endOfPassWriteIndex: first + 1 };
  }

  resolve(encoder) {
    this.copied = this.idle;
    if (!this.copied) return;
    encoder.resolveQuerySet(this.queries, 0, 4, this.resolved, 0);
    encoder.copyBufferToBuffer(this.resolved, 0, this.readback, 0, 32);
  }

  async collect() {
    if (!this.copied) return;
    this.idle = false;
    const { samples } = this;
    try {
      await this.readback.mapAsync(GPUMapMode.READ);
      const [a, b, c, d] = new BigInt64Array(this.readback.getMappedRange().slice(0));
      this.readback.unmap();

      // Discard samples collected before a reset while the read was pending.
      if (samples !== this.samples) return;
      this.add('physics', Number(b - a) / 1e6);
      this.add('drawing', Number(d - c) / 1e6);
    } catch (error) {
      console.warn('Could not read the GPU times.', error);
    } finally {
      this.idle = true;
    }
  }

  add(name, milliseconds) {
    const list = this.samples[name];
    list.push(milliseconds);
    if (list.length > 120) list.shift();
  }

  median(name) {
    const list = [...this.samples[name]].sort((a, b) => a - b);
    return list.length ? list[list.length >> 1] : NaN;
  }

  reset() {
    this.samples = { physics: [], drawing: [] };
  }
}

async function main() {
  if (!navigator.gpu) fail('This browser has no WebGPU.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) fail('WebGPU found no graphics adapter.');
  const timed = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({ requiredFeatures: timed ? ['timestamp-query'] : [] });
  let lost = false;
  device.lost.then((info) => {
    lost = true;
    message.textContent = `The graphics device was lost. Reload the page to restart. ${info.message}`;
  });
  device.addEventListener('uncapturederror', (event) => {
    message.textContent = event.error.message;
    console.error(event.error.message);
  });

  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const linearFormat = `${format}-srgb`;
  context.configure({ device, format, viewFormats: [linearFormat], alphaMode: 'opaque' });
  const sceneBuffer = device.createBuffer({ size: SCENE_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  // Build one compute pipeline per effect. The drawing pipelines share a fragment
  // shader and choose a vertex shader for each kind of geometry.
  const drawModule = await loadShader(device, 'draw');
  const drawPipeline = (entryPoint, topology = 'triangle-list', transparent = false) => device.createRenderPipelineAsync({
    label: entryPoint,
    layout: 'auto',
    vertex: { module: drawModule, entryPoint },
    fragment: {
      module: drawModule,
      entryPoint: 'paint',
      targets: [{
        format,
        blend: transparent ? {
          color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
          alpha: { srcFactor: 'one', dstFactor: 'one' },
        } : undefined,
      }],
    },
    primitive: { topology },
    depthStencil: { format: 'depth24plus', depthCompare: 'less', depthWriteEnabled: !transparent },
    multisample: { count: SAMPLES },
  });

  // Draw flames and mist in two passes over the finished scene. The first stores their light and the
  // distance to solid objects at half resolution. The second blends the light over the picture. It
  // draws to an sRGB view, so that light adds up in linear colour.
  const volumeModule = await loadShader(device, 'volume');
  const volumePipeline = (entryPoint, targets) => device.createRenderPipelineAsync({
    label: entryPoint,
    layout: 'auto',
    vertex: { module: volumeModule, entryPoint: 'screen_vertex' },
    fragment: { module: volumeModule, entryPoint, targets },
  });
  const [march, blend] = await Promise.all([
    volumePipeline('march', [{ format: 'rgba16float' }, { format: 'r32float' }]),
    volumePipeline('blend', [{
      format: linearFormat,
      blend: {
        color: { srcFactor: 'one', dstFactor: 'src-alpha' },
        alpha: { srcFactor: 'zero', dstFactor: 'one' },
      },
    }]),
  ]);

  const constants = await loadConstants();
  const stepPipeline = async (name) => device.createComputePipelineAsync({
    label: name,
    layout: 'auto',
    compute: { module: await loadShader(device, name), entryPoint: EFFECTS[name].entry, constants: constants[name] },
  });

  // Give the passes of all grids one layout, so they can share bind groups. The step data
  // has a dynamic offset because each step in a frame needs its own.
  const gridLayout = device.createBindGroupLayout({
    entries: [
      { type: 'uniform' },
      { type: 'uniform', hasDynamicOffset: true, minBindingSize: GRID_STEP_BYTES },
      { type: 'read-only-storage' },
      { type: 'storage' },
    ].map((buffer, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer })),
  });
  const gridPasses = {};
  await Promise.all(Object.entries(GRIDS).map(async ([name, { passes }]) => {
    const module = await loadShader(device, name);
    const layout = device.createPipelineLayout({ bindGroupLayouts: [gridLayout] });
    gridPasses[name] = await Promise.all(passes.map((entryPoint) => device.createComputePipelineAsync({
      label: entryPoint,
      layout,
      compute: { module, entryPoint },
    })));
  }));

  const [ground, capsule, pondWall, campfire, rock, pond, snow, flagpole, grass, leaves, smoke_trail, embers, rain, swing, hair, ferns, tree, flag] = await Promise.all([
    drawPipeline('ground_vertex'),
    drawPipeline('capsule_vertex'),
    drawPipeline('pond_wall_vertex'),
    drawPipeline('campfire_vertex'),
    drawPipeline('rock_vertex'),
    drawPipeline('pond_vertex'),
    drawPipeline('snow_vertex'),
    drawPipeline('flagpole_vertex'),
    drawPipeline('grass_vertex', 'triangle-strip'),
    drawPipeline('leaf_vertex'),
    drawPipeline('smoke_vertex', 'triangle-list', true),
    drawPipeline('ember_vertex', 'triangle-list', true),
    drawPipeline('rain_vertex', 'triangle-list', true),
    drawPipeline('swing_vertex'),
    drawPipeline('hair_vertex'),
    drawPipeline('fern_vertex'),
    drawPipeline('tree_vertex'),
    drawPipeline('flag_vertex'),
  ]);
  const drawings = { grass, leaves, smoke_trail, embers, rain, swing, hair, ferns, tree, flag, pond, snow };

  // Switch off the effects that this browser cannot run.
  const hasScratch = navigator.gpu.wgslLanguageFeatures?.has(SCRATCH_FEATURE) ?? false;
  const controlOf = (name) => controls[EFFECTS[name].control ?? name];
  const supported = Object.keys(EFFECTS).filter((name) => {
    if (!EFFECTS[name].scratch || hasScratch) return true;
    const control = controlOf(name);
    control.checked = false;
    control.disabled = true;
    control.setAttribute('aria-describedby', 'notice');
    document.querySelector('#notice').textContent = `The tree, its swing and the flag need a browser with the WGSL feature ${SCRATCH_FEATURE}.`;
    return false;
  });
  const steps = {};
  await Promise.all(supported.map(async (name) => { steps[name] = await stepPipeline(name); }));

  // One buffer holds the state of the campfire. It starts with zeros. Its update
  // writes it at binding 1. Other shaders read it at `CAMPFIRE.binding`.
  const campfireBuffer = device.createBuffer({ label: 'campfire', size: CAMPFIRE.bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const campfireEntry = { binding: CAMPFIRE.binding, resource: { buffer: campfireBuffer } };
  const campfireStep = await device.createComputePipelineAsync({
    label: 'step_campfire',
    layout: 'auto',
    compute: { module: await loadShader(device, 'step_campfire'), entryPoint: 'step_campfire' },
  });
  const campfireStepGroup = device.createBindGroup({
    layout: campfireStep.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: sceneBuffer } }, { binding: 1, resource: { buffer: campfireBuffer } }],
  });

  const sceneGroup = (pipeline) => device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: sceneBuffer } }, campfireEntry],
  });
  const campfireGroup = sceneGroup(campfire);
  const groundGroup = sceneGroup(ground);
  const capsuleGroup = sceneGroup(capsule);
  const flagpoleGroup = sceneGroup(flagpole);
  const pondWallGroup = sceneGroup(pondWall);

  // Bake the stationary rock once before the first frame. The bake shader writes the grid
  // at binding 0. Simulation and drawing read the same buffer at `ROCK.binding`.
  const rockBuffer = device.createBuffer({ label: 'rock', size: ROCK.count * 4, usage: GPUBufferUsage.STORAGE });
  const rockEntry = { binding: ROCK.binding, resource: { buffer: rockBuffer } };
  const bake = await device.createComputePipelineAsync({
    label: 'bake_rock',
    layout: 'auto',
    compute: { module: await loadShader(device, 'bake_rock'), entryPoint: 'bake_rock' },
  });
  const bakeEncoder = device.createCommandEncoder();
  const bakePass = bakeEncoder.beginComputePass();
  bakePass.setPipeline(bake);
  bakePass.setBindGroup(0, device.createBindGroup({
    layout: bake.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: rockBuffer } }],
  }));
  bakePass.dispatchWorkgroups(Math.ceil(ROCK.count / 64));
  bakePass.end();
  device.queue.submit([bakeEncoder.finish()]);
  const rockGroup = device.createBindGroup({
    layout: rock.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: sceneBuffer } }, rockEntry, campfireEntry],
  });

  // Each grid starts with two zeroed buffers for still water or untouched snow. After each
  // pass, `newest` identifies the buffer to read next.
  const grids = {};
  const stepSpacing = Math.max(GRID_STEP_BYTES, device.limits.minUniformBufferOffsetAlignment);
  const mostSteps = Math.ceil(MAX_FRAME_DT / GRID_DT) + 1;
  const stepBuffer = device.createBuffer({ size: stepSpacing * mostSteps, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  function resetGrid(name) {
    const { stride, binding, size } = GRIDS[name];
    grids[name]?.copies.forEach((buffer) => buffer.destroy());
    const copies = [0, 1].map((i) => device.createBuffer({ label: `${name} ${i}`, size: size[0] * size[1] * stride, usage: GPUBufferUsage.STORAGE }));
    const step = [0, 1].map((from) => device.createBindGroup({
      layout: gridLayout,
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer } },
        { binding: 1, resource: { buffer: stepBuffer, size: GRID_STEP_BYTES } },
        { binding: 2, resource: { buffer: copies[from] } },
        { binding: 3, resource: { buffer: copies[1 - from] } },
      ],
    }));
    const draw = drawings[name] && copies.map((buffer) => device.createBindGroup({
      layout: drawings[name].getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer } },
        { binding, resource: { buffer } },
        campfireEntry,
      ],
    }));
    grids[name] = { copies, step, draw, newest: 0, isNew: true };
  }
  Object.keys(GRIDS).forEach(resetGrid);

  // Simulation and drawing share one buffer per effect. Restarting replaces it with a zeroed
  // buffer. On the first update, plants start at rest, hair starts straight, the flag starts
  // flat and the swing starts pulled to one side. A zero lifetime starts a new particle.
  const states = {};
  function restart(names) {
    for (const name of names) {
      states[name]?.buffer.destroy();
      const items = EFFECTS[name].count();
      const buffer = device.createBuffer({ label: name, size: items * EFFECTS[name].stride, usage: GPUBufferUsage.STORAGE });
      states[name] = { items, buffer };
    }

    // Rebuild bindings for all effects so none still refer to a replaced buffer.
    for (const name of supported) {
      const { binding, stepReads = {}, drawReads = {} } = EFFECTS[name];
      const group = (pipeline, slot, readsRock, readsFire, reads) => device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: sceneBuffer } },
          { binding: slot, resource: { buffer: states[name].buffer } },
          ...(readsRock ? [rockEntry] : []),
          ...(readsFire ? [campfireEntry] : []),
          ...Object.entries(reads).map(([other, at]) => ({ binding: at, resource: { buffer: states[other].buffer } })),
        ],
      });

      // Bind the latest snow and water buffers after recording the grid passes.
      states[name].step = GRID_READERS[name] ? null : group(steps[name], 1, ROCK.steps.includes(name), CAMPFIRE.steps.includes(name), stepReads);
      states[name].draw = drawings[name] && group(drawings[name], binding, ROCK.drawings.includes(name), true, drawReads);
    }
  }
  restart(supported);
  const readerGroup = (name) => device.createBindGroup({
    layout: steps[name].getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: sceneBuffer } },
      { binding: 1, resource: { buffer: states[name].buffer } },
      ...(ROCK.steps.includes(name) ? [rockEntry] : []),
      ...(CAMPFIRE.steps.includes(name) ? [campfireEntry] : []),
      ...Object.entries(GRID_READERS[name]).map(([grid, binding]) => (
        { binding, resource: { buffer: grids[grid].copies[grids[grid].newest] } }
      )),
    ],
  });

  const timer = timed ? new GpuTimer(device) : null;
  controls.addEventListener('submit', (event) => event.preventDefault());
  controls.addEventListener('change', (event) => {
    // Restart a re-enabled effect at the capsule's current position to avoid resuming stale
    // motion.
    const { name, checked } = event.target;
    if (checked && GRIDS[name]) resetGrid(name);
    if (checked && name === 'campfire') device.queue.writeBuffer(campfireBuffer, 0, new Uint8Array(CAMPFIRE.bytes));
    if (checked) restart(supported.filter((effect) => controlOf(effect) === event.target));
    if (name === 'blades') restart(['grass']);
    timer?.reset();
  });

  // Project pointer positions onto the ground to steer the capsule. Arrow keys adjust
  // its target and Escape restores automatic motion.
  const eye = [0, 3.4, 9.5];
  const fov = 0.8;
  const camera = lookAt(eye, [0, 0.6, 0]);
  const walker = { x: 0, z: 0, vx: 0, vz: 0, target: null };
  function groundPoint(event) {
    const box = canvas.getBoundingClientRect();
    const x = ((event.clientX - box.left) / box.width * 2 - 1) * Math.tan(fov / 2) * box.width / box.height;
    const y = (1 - (event.clientY - box.top) / box.height * 2) * Math.tan(fov / 2);
    const ray = camera.right.map((r, i) => r * x + camera.up[i] * y - camera.back[i]);
    if (ray[1] > -0.05) return walker.target;
    const t = -eye[1] / ray[1];
    const clamp = (v) => Math.max(-10, Math.min(10, v));
    return { x: clamp(eye[0] + ray[0] * t), z: clamp(eye[2] + ray[2] * t) };
  }
  canvas.addEventListener('pointerdown', (event) => {
    canvas.setPointerCapture(event.pointerId);
    walker.target = groundPoint(event);
  });
  canvas.addEventListener('pointermove', (event) => {
    if (canvas.hasPointerCapture(event.pointerId)) walker.target = groundPoint(event);
  });
  const arrows = { ArrowLeft: [-0.5, 0], ArrowRight: [0.5, 0], ArrowUp: [0, -0.5], ArrowDown: [0, 0.5] };
  canvas.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') walker.target = null;
    if (!arrows[event.key]) return;
    event.preventDefault();
    const [x, z] = arrows[event.key];
    const from = walker.target ?? walker;
    const clamp = (v) => Math.max(-10, Math.min(10, v));
    walker.target = { x: clamp(from.x + x), z: clamp(from.z + z) };
  });
  const showSpeed = () => { controls.speed.value = `${controls.wind.value} m/s`; };
  controls.wind.addEventListener('input', showSpeed);
  showSpeed();

  // Match the field order and alignment of `Scene` in `scene.wesl`. The three views let
  // us write integers and floats into the same buffer without converting between them.
  const scene = new ArrayBuffer(SCENE_BYTES);
  const floats = new Float32Array(scene);
  const integers = new Uint32Array(scene);
  const signed = new Int32Array(scene);
  let snowWindow = [0, 0];
  const drift = [0, 0, 0];
  const mistDrift = [0, 0, 0];
  const period = 64;
  function writeScene(dt, frame) {
    const projection = perspective(fov, canvas.width / canvas.height, 0.1, 100);
    floats.set(multiply(projection, camera.matrix), 0);
    floats.set([...eye, dt], 16);
    floats.set([walker.x, 0.3, walker.z, 0.3], 20);
    floats.set([walker.x, 1.1, walker.z], 24);
    integers[27] = frame;
    floats.set([walker.vx, 0, walker.vz], 28);
    integers[31] = Number(controls.pond.checked);

    // Move the pattern across the view once per frame. Wrap each drift component at the
    // repeat distance as `wind_advance` does.
    const speed = Number(controls.wind.value);
    const velocity = [0.96 * speed, 0, 0.28 * speed];
    velocity.forEach((v, i) => { drift[i] = (((drift[i] + v * dt) % period) + period) % period; });
    floats.set([...velocity, 0.6 * speed], 32);
    floats.set([...drift, 0.25 * speed], 36);
    floats.set([period, period, period], 40);
    integers[43] = 7;
    integers.set([10, 10, 10], 44);
    integers.set([40, 40, 40], 48);
    signed.set(snowWindow, 52);
    integers[54] = Number(controls.snow.checked);
    integers[55] = Number(controls.meadow.checked);
    integers[56] = Number(controls.rock.checked);
    floats[57] = Number(controls.night.checked);
    integers[58] = Number(controls.campfire.checked);
    integers[59] = Number(controls.mist.checked);
    velocity.forEach((v, i) => { mistDrift[i] = (((mistDrift[i] + MIST_SPEED * v * dt) % period) + period) % period; });
    floats.set(mistDrift, 60);
    device.queue.writeBuffer(sceneBuffer, 0, scene);
  }

  // Write one record per complete grid step and return the count. Carry the unused fraction of
  // a step into the next frame.
  let gridTime = 0;
  let gridSteps = 0;
  function writeGridSteps(dt) {
    gridTime += dt;
    const count = Math.min(Math.floor(gridTime / GRID_DT), mostSteps);
    gridTime -= count * GRID_DT;
    if (!count) return 0;

    // Keep the window centred on the capsule as far as the snow boundaries allow. Move it only
    // on frames with a step. The first step reads the previous window and later steps read the
    // new one.
    const oldWindow = snowWindow;
    snowWindow = [walker.x, walker.z].map((v, i) => {
      const centred = Math.floor(v / SNOW.spacing) - GRIDS.snow.size[i] / 2;
      const last = SNOW.first[i] + SNOW.size[i] - GRIDS.snow.size[i];
      return Math.min(Math.max(centred, SNOW.first[i]), last);
    });
    const data = new ArrayBuffer(stepSpacing * count);
    for (let i = 0; i < count; i++) {
      const secondsAgo = gridTime + (count - 1 - i) * GRID_DT;
      new Float32Array(data, i * stepSpacing, 2).set([GRID_DT, secondsAgo]);
      new Uint32Array(data, i * stepSpacing + 8, 2).set([gridSteps++, Number(controls.rain.checked)]);
      new Int32Array(data, i * stepSpacing + 16, 2).set(i ? snowWindow : oldWindow);
      new Uint32Array(data, i * stepSpacing + 24, 1).set([Number(i === 0 && grids.pond.isNew)]);
    }
    if (controls.pond.checked) grids.pond.isNew = false;
    device.queue.writeBuffer(stepBuffer, 0, data);
    return count;
  }

  let colour;
  let depth;
  let gasLight;
  let gasDistance;
  let sharedEntries;
  let blendEntries;
  function fitCanvas() {
    const largest = Math.max(canvas.clientWidth, canvas.clientHeight, 1);
    const scale = Math.min(devicePixelRatio, 2, device.limits.maxTextureDimension2D / largest);
    const width = Math.max(1, Math.floor(canvas.clientWidth * scale));
    const height = Math.max(1, Math.floor(canvas.clientHeight * scale));
    if (colour && canvas.width === width && canvas.height === height) return;
    canvas.width = width;
    canvas.height = height;
    for (const texture of [colour, depth, gasLight, gasDistance]) texture?.destroy();
    const readable = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    const target = { size: [width, height], sampleCount: SAMPLES };
    colour = device.createTexture({ ...target, format, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    depth = device.createTexture({ ...target, format: 'depth24plus', usage: readable });

    // Match the bindings in `volume.wesl`.
    const half = { size: [Math.ceil(width / 2), Math.ceil(height / 2)], usage: readable };
    gasLight = device.createTexture({ ...half, format: 'rgba16float' });
    gasDistance = device.createTexture({ ...half, format: 'r32float' });
    sharedEntries = [
      { binding: 0, resource: { buffer: sceneBuffer } },
      { binding: 15, resource: depth.createView() },
      campfireEntry,
    ];
    blendEntries = [
      { binding: 16, resource: gasLight.createView() },
      { binding: 17, resource: gasDistance.createView() },
    ];
  }

  // Both volume passes read the mist cells written last, so build their bind groups in each frame.
  const volumeGroup = (pipeline, entries) => device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      ...sharedEntries,
      { binding: MIST_BINDING, resource: { buffer: grids.mist.copies[grids.mist.newest] } },
      ...entries,
    ],
  });

  let frame = 0;
  let last = performance.now();
  let shown = last;
  let frames = 0;
  function tick(now) {
    if (lost) return;

    // Clamp the step to 1 ms through 1/30 s. After a long pause the simulation slows
    // down instead of taking one large step.
    const dt = Math.min(Math.max((now - last) / 1000, 0.001), MAX_FRAME_DT);
    last = now;
    fitCanvas();

    // Ease towards the target and cap the capsule's speed at 8 m/s.
    const goal = walker.target ?? { x: 4 * Math.sin(now / 2600), z: 2.2 * Math.sin(now / 1700) };
    const step = [goal.x - walker.x, goal.z - walker.z];
    const reach = Math.min((8 * dt) / Math.max(Math.hypot(...step), 1e-6), 1 - Math.exp(-13 * dt));
    walker.vx = (step[0] * reach) / dt;
    walker.vz = (step[1] * reach) / dt;
    walker.x += step[0] * reach;
    walker.z += step[1] * reach;
    const gridCount = writeGridSteps(dt);
    writeScene(dt, frame);

    const activeGrids = Object.keys(GRIDS).filter((name) => controls[name].checked);
    const active = supported.filter((name) => name === 'grass' || controlOf(name).checked);
    const encoder = device.createCommandEncoder();
    const physics = encoder.beginComputePass({ timestampWrites: timer?.writes(0) });

    // Update the pond and snow before checking particles for contact with them.
    // Swap buffers after every pass, including each snow spread pass.
    for (const name of activeGrids) {
      const grid = grids[name];
      for (let i = 0; i < gridCount; i++) {
        for (const pipeline of gridPasses[name]) {
          physics.setPipeline(pipeline);
          physics.setBindGroup(0, grid.step[grid.newest], [i * stepSpacing]);
          physics.dispatchWorkgroups(...GRIDS[name].size.map((cells) => Math.ceil(cells / 8)));
          grid.newest = 1 - grid.newest;
        }
      }
    }

    // Update the campfire before the embers and leaves that read it.
    if (controls.campfire.checked) {
      physics.setPipeline(campfireStep);
      physics.setBindGroup(0, campfireStepGroup);
      physics.dispatchWorkgroups(1);
    }
    for (const name of active) {
      physics.setPipeline(steps[name]);
      physics.setBindGroup(0, states[name].step ?? readerGroup(name));
      physics.dispatchWorkgroups(Math.ceil(states[name].items / EFFECTS[name].perGroup));
    }
    physics.end();

    // Time all drawing from the start of the scene to the end of the last pass.
    const [r, g, b] = controls.night.checked ? NIGHT_SKY : DAY_SKY;
    const picture = context.getCurrentTexture();
    const hasGas = controls.campfire.checked || controls.mist.checked;
    const drawingTimes = timer?.writes(2);
    const { querySet, beginningOfPassWriteIndex, endOfPassWriteIndex } = drawingTimes ?? {};
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: colour.createView(),
        resolveTarget: picture.createView(),
        clearValue: { r, g, b, a: 1 },
        loadOp: 'clear',
        storeOp: 'discard',
      }],
      depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: hasGas ? 'store' : 'discard' },
      timestampWrites: timer && hasGas ? { querySet, beginningOfPassWriteIndex } : drawingTimes,
    });
    const draw = (pipeline, group, vertices, instances = 1) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.draw(vertices, instances);
    };
    draw(ground, groundGroup, 6);
    draw(capsule, capsuleGroup, 24 * 17 * 6);
    if (controls.rock.checked) draw(rock, rockGroup, ROCK.vertices);
    if (activeGrids.includes('pond')) draw(pondWall, pondWallGroup, 36, 4);
    if (controls.campfire.checked) draw(campfire, campfireGroup, CAMPFIRE.vertices, CAMPFIRE.parts);
    for (const name of activeGrids.filter((name) => drawings[name])) {
      draw(drawings[name], grids[name].draw[grids[name].newest], GRIDS[name].vertices);
    }

    if (active.includes('flag')) draw(flagpole, flagpoleGroup, 6);

    // Draw transparent effects last, over everything solid.
    const isTransparent = (name) => ['smoke_trail', 'embers', 'rain'].includes(name);
    const drawn = active.filter((name) => drawings[name]);
    const order = [...drawn.filter((name) => !isTransparent(name)), ...drawn.filter(isTransparent)];
    for (const name of order) draw(drawings[name], states[name].draw, EFFECTS[name].vertices, states[name].items);
    pass.end();

    // Draw the flames and mist over the scene.
    if (hasGas) {
      const clear = { loadOp: 'clear', storeOp: 'store' };
      const marching = encoder.beginRenderPass({
        colorAttachments: [gasLight, gasDistance].map((texture) => ({ ...clear, view: texture.createView() })),
      });
      marching.setPipeline(march);
      marching.setBindGroup(0, volumeGroup(march, []));
      marching.draw(3);
      marching.end();
      const blending = encoder.beginRenderPass({
        colorAttachments: [{ view: picture.createView({ format: linearFormat }), loadOp: 'load', storeOp: 'store' }],
        timestampWrites: timer ? { querySet, endOfPassWriteIndex } : undefined,
      });
      blending.setPipeline(blend);
      blending.setBindGroup(0, volumeGroup(blend, blendEntries));
      blending.draw(3);
      blending.end();
    }
    timer?.resolve(encoder);
    device.queue.submit([encoder.finish()]);
    timer?.collect();

    // Refresh the displayed frame rate and pass timings about twice per second.
    frame++;
    frames++;
    if (now - shown > 500) {
      document.querySelector('#fps').textContent = Math.round((frames * 1000) / (now - shown));
      for (const name of ['physics', 'drawing']) {
        const value = timer?.median(name);
        document.querySelector(`#${name}`).textContent = value >= 0 ? `${value.toFixed(1)} ms` : 'unknown';
      }
      shown = now;
      frames = 0;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

main().catch((error) => {
  message.textContent ||= error.message;
  console.error(error);
});
