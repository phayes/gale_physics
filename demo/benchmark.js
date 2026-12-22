// Measure the GPU time of one update of each effect.
//
// Press Run, or open the page with `?run` to start at once. The results also go to the console
// as one line of JSON that starts with `BENCHMARK`.
//
// Browsers round GPU timestamps, often to 0.1 ms. Each sample therefore repeats the update until
// the pass takes at least `TARGET_MS`, then divides by the number of repeats. A result that stays
// shorter at `MOST_REPEATS` is marked with `~`.
//
// The capsule, the wind and the balls stay where they are, so the effects come to rest or sway
// steadily. A moving scene can cost more where more elements touch something.

const SAMPLES = 25;
const TARGET_MS = 8;
const MOST_REPEATS = 8192;
const WARM_UP_UPDATES = 60;
const SCENE_BYTES = 240;
const ROCK_COUNT = 33 ** 3;

const status = document.querySelector('#status');
const button = document.querySelector('button');
const rows = document.querySelector('tbody');

// Effects from the demo. Each entry gives the shader, the number of elements, the bytes for each
// and the elements that one workgroup updates. `meadow` turns on shared distant grass, which
// skips the blades that the grid covers. Add the time of the meadow grid to compare.
const EFFECTS = [
  { name: 'Ropes of 32 points', shader: 'ropes', entry: 'step_ropes', count: 256 * 32, stride: 32, perGroup: 32 },
  { name: 'Flags of 512 points', shader: 'flag', entry: 'step_flag', count: 64 * 512, stride: 32, perGroup: 512 },
  { name: 'Trees of 32 points', shader: 'trees', entry: 'step_trees', count: 256 * 32, stride: 64, perGroup: 32 },
  { name: 'Grass, every blade', shader: 'grass', entry: 'step_grass', count: 100000, stride: 16, perGroup: 64, rock: true },
  { name: 'Grass, near blades only', shader: 'grass', entry: 'step_grass', count: 100000, stride: 16, perGroup: 64, rock: true, meadow: true },
  { name: 'Grass, every blade', shader: 'grass', entry: 'step_grass', count: 1000000, stride: 16, perGroup: 64, rock: true },
  { name: 'Grass, near blades only', shader: 'grass', entry: 'step_grass', count: 1000000, stride: 16, perGroup: 64, rock: true, meadow: true },
  { name: 'Shared grass grid, 96 × 96', shader: 'meadow', entry: 'step_meadow', count: 96 * 96, stride: 24, perGroup: 64 },
];

// Grids that read one buffer and write the other in each pass. One update runs all `passes`.
const GRIDS = [128, 256].flatMap((size) => [
  { name: `Water, ${size} × ${size}`, shader: 'benchmark_water', passes: ['step_water'], stride: 12, size },
  { name: `Soft ground, ${size} × ${size}`, shader: 'benchmark_ground', passes: ['press_ground', 'spread_ground', 'spread_ground'], stride: 20, size },
]);

async function loadText(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} is missing. Run: cargo run --example link_demo`);
  return response.text();
}

// Fill the demo's `Scene` with a 5 m/s wind and a capsule that moves through the field.
function sceneData(hasMeadow) {
  const scene = new ArrayBuffer(SCENE_BYTES);
  const floats = new Float32Array(scene);
  const integers = new Uint32Array(scene);
  floats.set([0, 3.4, 9.5, 1 / 60], 16);
  floats.set([1, 0.3, 0, 0.3], 20);
  floats.set([1, 1.1, 0], 24);
  floats.set([1, 0, 0.5], 28);
  floats.set([4.8, 0, 1.4, 3], 32);
  floats.set([0, 0, 0, 1.25], 36);
  floats.set([64, 64, 64], 40);
  integers[43] = 7;
  integers.set([10, 10, 10], 44);
  integers.set([40, 40, 40], 48);
  integers[55] = Number(hasMeadow);
  integers[56] = 1;
  return scene;
}

class Benchmark {
  constructor(device, constants) {
    this.device = device;
    this.constants = constants;
    this.queries = device.createQuerySet({ type: 'timestamp', count: 2 });
    this.resolved = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.readback = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }

  async pipeline(shader, entryPoint) {
    const module = this.device.createShaderModule({ label: shader, code: await loadText(`generated/${shader}.wgsl`) });
    return this.device.createComputePipelineAsync({
      label: entryPoint,
      layout: 'auto',
      compute: { module, entryPoint, constants: this.constants[shader] },
    });
  }

  buffer(size, usage, data) {
    const buffer = this.device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
    if (data) this.device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  }

  group(pipeline, buffers) {
    return this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: Object.entries(buffers).map(([binding, buffer]) => ({ binding: Number(binding), resource: { buffer } })),
    });
  }

  // Run `update` `repeats` times in one pass and return the milliseconds that the pass took.
  async time(update, repeats) {
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass({
      timestampWrites: { querySet: this.queries, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 },
    });
    for (let i = 0; i < repeats; i++) update(pass);
    pass.end();
    encoder.resolveQuerySet(this.queries, 0, 2, this.resolved, 0);
    encoder.copyBufferToBuffer(this.resolved, 0, this.readback, 0, 16);
    this.device.queue.submit([encoder.finish()]);
    await this.readback.mapAsync(GPUMapMode.READ);
    const [start, end] = new BigInt64Array(this.readback.getMappedRange().slice(0));
    this.readback.unmap();
    return Number(end - start) / 1e6;
  }

  // Warm up in short passes. Then double the repeats until the median pass fills the target time.
  async measure(update) {
    for (let i = 0; i < WARM_UP_UPDATES; i += 4) await this.time(update, 4);
    for (let repeats = 1; ; repeats *= 2) {
      // Skip the full set of samples while a single pass is already too short.
      const isLast = repeats >= MOST_REPEATS;
      if (!isLast && await this.time(update, repeats) < TARGET_MS) continue;

      const passes = [];
      for (let i = 0; i < SAMPLES; i++) passes.push(await this.time(update, repeats));
      passes.sort((a, b) => a - b);
      const isRough = passes[SAMPLES >> 1] < TARGET_MS;
      if (isRough && !isLast) continue;

      const [median, fastest, slowest] = [SAMPLES >> 1, 0, SAMPLES - 1].map((i) => (1000 * passes[i]) / repeats);
      return { median, fastest, slowest, repeats, isRough };
    }
  }

  async effect({ shader, entry, count, stride, perGroup, rock, meadow }, rockBuffer) {
    const pipeline = await this.pipeline(shader, entry);
    const scene = this.buffer(SCENE_BYTES, GPUBufferUsage.UNIFORM, sceneData(meadow));
    const states = this.buffer(count * stride, GPUBufferUsage.STORAGE);
    const group = this.group(pipeline, { 0: scene, 1: states, ...(rock ? { 13: rockBuffer } : {}) });
    const result = await this.measure((pass) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(count / perGroup));
    });
    [scene, states].forEach((buffer) => buffer.destroy());
    return result;
  }

  async grid({ shader, passes, stride, size }) {
    // Rest a ball 0.1 deep in the middle. The cells are 0.025 wide.
    const data = new ArrayBuffer(32);
    new Float32Array(data).set([0.0125 * size, 0.2, 0.0125 * size, 0, 1 / 120]);
    new Uint32Array(data)[3] = size;
    const settings = this.buffer(32, GPUBufferUsage.UNIFORM, data);
    const copies = [0, 1].map(() => this.buffer(size * size * stride, GPUBufferUsage.STORAGE));
    const steps = [];
    for (const entry of passes) {
      const pipeline = await this.pipeline(shader, entry);
      const groups = [0, 1].map((from) => this.group(pipeline, { 0: settings, 1: copies[from], 2: copies[1 - from] }));
      steps.push({ pipeline, groups });
    }
    let newest = 0;
    const result = await this.measure((pass) => {
      for (const { pipeline, groups } of steps) {
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, groups[newest]);
        pass.dispatchWorkgroups(Math.ceil(size / 8), Math.ceil(size / 8));
        newest = 1 - newest;
      }
    });
    [settings, ...copies].forEach((buffer) => buffer.destroy());
    return result;
  }

  // Fill the grid of rock distances that the grass reads.
  async bakeRock() {
    const pipeline = await this.pipeline('bake_rock', 'bake_rock');
    const rock = this.buffer(ROCK_COUNT * 4, GPUBufferUsage.STORAGE);
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, this.group(pipeline, { 0: rock }));
    pass.dispatchWorkgroups(Math.ceil(ROCK_COUNT / 64));
    pass.end();
    this.device.queue.submit([encoder.finish()]);
    return rock;
  }
}

function addRow({ name, count, median, fastest, slowest, isRough }) {
  const row = rows.insertRow();
  const cells = [name, count.toLocaleString('en'), (isRough ? '~' : '') + median.toFixed(1), fastest.toFixed(1), slowest.toFixed(1), ((1000 * median) / count).toFixed(2)];
  cells.forEach((text) => { row.insertCell().textContent = text; });
}

async function run() {
  rows.replaceChildren();
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('This browser has no WebGPU.');
  if (!adapter.features.has('timestamp-query')) throw new Error('This browser cannot time the GPU.');
  const device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
  try {
    await measureAll(adapter, device);
  } finally {
    device.destroy();
  }
}

async function measureAll(adapter, device) {
  // Stop at the first error, because later times would mean nothing.
  let failure = null;
  device.lost.then((info) => { failure ??= `The graphics device was lost. ${info.message}`; });
  device.addEventListener('uncapturederror', (event) => { failure ??= event.error.message; });

  const { vendor, architecture, description } = adapter.info;
  const gpu = [vendor, architecture, description].filter(Boolean).join(' ');
  const benchmark = new Benchmark(device, JSON.parse(await loadText('generated/constants.json')));
  const rock = await benchmark.bakeRock();
  const results = [];
  for (const entry of [...EFFECTS, ...GRIDS]) {
    status.textContent = `Measuring on ${gpu}: ${entry.name}`;
    const count = entry.count ?? entry.size ** 2;
    const result = { name: entry.name, count, ...await (entry.size ? benchmark.grid(entry) : benchmark.effect(entry, rock)) };
    if (failure) throw new Error(`${entry.name}: ${failure}`);
    results.push(result);
    addRow(result);
  }
  status.textContent = `Finished on ${gpu}.`;
  console.log(`BENCHMARK ${JSON.stringify({ gpu, results })}`);
}

async function start() {
  button.disabled = true;
  try {
    await run();
  } catch (error) {
    status.textContent = error.message;
    console.error(`BENCHMARK FAILED ${error.message}`);
  } finally {
    button.disabled = false;
  }
}

button.addEventListener('click', start);
if (new URLSearchParams(location.search).has('run')) start();
