// Measure GPU time per simulation update in microseconds. Click Run or add `?run` to the URL
// to start automatically. The console prints `BENCHMARK` followed by a JSON object on one line.
//
// Browsers can round GPU timestamps. To reduce the effect of rounding, time a batch of updates
// and divide by the batch size. A `~` marks a median batch time below `TARGET_MS` even at
// `MOST_REPEATS` updates.
//
// The capsule, wind pattern and balls stay fixed between updates. A moving scene may take
// longer if more objects collide.

import { bakeWind } from './wind.js';

const SAMPLES = 25;
const TARGET_MS = 8;
const MOST_REPEATS = 8192;
const WARM_UP_UPDATES = 60;
const SCENE_BYTES = 240;
const ROCK_COUNT = 33 ** 3;

const status = document.querySelector('#status');
const button = document.querySelector('button');
const rows = document.querySelector('tbody');

// `count` is the number of elements, `stride` is the size of one element in bytes and
// `perGroup` is the number of elements one workgroup updates.
//
// With `meadow` enabled, grass skips individual updates for distant blades. Add the shared
// grass grid time to the near-blades time before comparing with the cost of all blades.
//
// To time trees and ropes separately, `reads` supplies fixed inputs at binding 2. Ropes hang
// from tree point 8. Trees use the first two rope points to find the direction of the pull.
// `floats` and `at` give the buffer length and starting offset in 32-bit floats.
const EFFECTS = [
  { name: 'Ropes of 32 points', shader: 'swing', entry: 'step_swing', count: 256 * 32, stride: 32, perGroup: 32, reads: { floats: 64 * 16, at: 8 * 16 + 12, values: [3.95, 2.49, -2.45] } },
  { name: 'Flags of 512 points', shader: 'flag', entry: 'step_flag', count: 64 * 512, stride: 32, perGroup: 512 },
  { name: 'Trees of 64 points', shader: 'tree', entry: 'step_tree', count: 256 * 64, stride: 64, perGroup: 64, reads: { floats: 32 * 8, at: 8, values: [0, -0.07, 0] } },
  { name: 'Grass, every blade', shader: 'grass', entry: 'step_grass', count: 100000, stride: 16, perGroup: 64, rock: true },
  { name: 'Grass, near blades only', shader: 'grass', entry: 'step_grass', count: 100000, stride: 16, perGroup: 64, rock: true, meadow: true },
  { name: 'Grass, every blade', shader: 'grass', entry: 'step_grass', count: 1000000, stride: 16, perGroup: 64, rock: true },
  { name: 'Grass, near blades only', shader: 'grass', entry: 'step_grass', count: 1000000, stride: 16, perGroup: 64, rock: true, meadow: true },
  { name: 'Shared grass grid, 96 × 96', shader: 'meadow', entry: 'step_meadow', count: 96 * 96, stride: 24, perGroup: 64 },
];

// One grid update runs all listed passes in order, swapping the two buffers after each pass.
const GRIDS = [128, 256].flatMap((size) => [
  { name: `Water, ${size} × ${size}`, shader: 'benchmark_water', passes: ['step_water'], stride: 12, size },
  { name: `Soft ground, ${size} × ${size}`, shader: 'benchmark_ground', passes: ['press_ground', 'spread_ground', 'spread_ground'], stride: 20, size },
]);

async function loadText(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} is missing. Run: cargo run --example link_demo`);
  return response.text();
}

// Keep the wind pattern fixed with a mean speed of 5 m/s. Reuse the same capsule each update.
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

  // Match the gust and eddy counts in `main.js`. On each axis, both counts
  // must be multiples of `wind_cells` in `breeze.wesl` so whole tiles fit.
  integers.set([8, 8, 8], 44);
  integers.set([40, 40, 40], 48);

  integers[55] = Number(hasMeadow);
  integers[56] = 1;
  return scene;
}

class Benchmark {
  constructor(device, constants) {
    this.device = device;
    this.constants = constants;
    this.queries = device.createQuerySet({ type: 'timestamp', count: 2 * SAMPLES });
    this.resolved = device.createBuffer({ size: 16 * SAMPLES, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.readback = device.createBuffer({ size: 16 * SAMPLES, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  }

  async module(shader) {
    return this.device.createShaderModule({ label: shader, code: await loadText(`generated/${shader}.wgsl`) });
  }

  async pipeline(shader, entryPoint) {
    const module = await this.module(shader);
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

  group(pipeline, buffers, others = []) {
    const entries = Object.entries(buffers).map(([binding, buffer]) => ({ binding: Number(binding), resource: { buffer } }));
    return this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [...entries, ...others] });
  }

  // Time `count` batches of `repeats` updates, up to `SAMPLES` batches. Return the batch
  // times in milliseconds, shortest first.
  async time(update, repeats, count = 1) {
    const encoder = this.device.createCommandEncoder();
    for (let i = 0; i < count; i++) {
      const pass = encoder.beginComputePass({
        timestampWrites: { querySet: this.queries, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 },
      });
      for (let j = 0; j < repeats; j++) update(pass);
      pass.end();
    }
    encoder.resolveQuerySet(this.queries, 0, 2 * count, this.resolved, 0);
    encoder.copyBufferToBuffer(this.resolved, 0, this.readback, 0, 16 * count);
    this.device.queue.submit([encoder.finish()]);

    await this.readback.mapAsync(GPUMapMode.READ);
    const stamps = new BigInt64Array(this.readback.getMappedRange().slice(0, 16 * count));
    this.readback.unmap();
    const passes = Array.from({ length: count }, (_, i) => Number(stamps[2 * i + 1] - stamps[2 * i]) / 1e6);
    return passes.sort((a, b) => a - b);
  }

  // After warm-up, double the batch size until the median reaches `TARGET_MS` or the batch
  // contains `MOST_REPEATS` updates.
  async measure(update) {
    for (let i = 0; i < WARM_UP_UPDATES; i += 4) await this.time(update, 4);
    for (let repeats = 1; ; repeats *= 2) {
      // Try one batch before spending time on a full set of samples.
      const isLast = repeats >= MOST_REPEATS;
      const [first] = await this.time(update, repeats);
      if (repeats >= 1024 &&!(first > 0)) throw new Error('The GPU timer does not advance.');
      if (!isLast && first < TARGET_MS) continue;

      const passes = await this.time(update, repeats, SAMPLES);
      const isRough = passes[SAMPLES >> 1] < TARGET_MS;
      if (isRough && !isLast) continue;

      const [median, fastest, slowest] = [SAMPLES >> 1, 0, SAMPLES - 1].map((i) => (1000 * passes[i]) / repeats);
      return { median, fastest, slowest, repeats, isRough };
    }
  }

  async effect({ shader, entry, count, stride, perGroup, reads, rock, meadow }, rockBuffer, windEntries) {
    const pipeline = await this.pipeline(shader, entry);
    const buffers = {
      0: this.buffer(SCENE_BYTES, GPUBufferUsage.UNIFORM, sceneData(meadow)),
      1: this.buffer(count * stride, GPUBufferUsage.STORAGE),
    };
    if (reads) {
      const data = new Float32Array(reads.floats);
      data.set(reads.values, reads.at);
      buffers[2] = this.buffer(data.byteLength, GPUBufferUsage.STORAGE, data);
    }
    const group = this.group(pipeline, { ...buffers, ...(rock ? { 13: rockBuffer } : {}) }, windEntries);
    const result = await this.measure((pass) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(count / perGroup));
    });
    Object.values(buffers).forEach((buffer) => buffer.destroy());
    return result;
  }

  async grid({ shader, passes, stride, size }) {
    // Centre the ball with its bottom 10 cm below the surface. Cells are 2.5 cm wide.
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

  // Compute distances to the rock once, outside the timed grass updates.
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
  // Record the first device error and check for it before reporting each result.
  let failure = null;
  device.lost.then((info) => { failure ??= `The graphics device was lost. ${info.message}`; });
  device.addEventListener('uncapturederror', (event) => { failure ??= event.error.message; });

  const { vendor, architecture, description } = adapter.info;
  const gpu = [vendor, architecture, description].filter(Boolean).join(' ');
  const benchmark = new Benchmark(device, JSON.parse(await loadText('generated/constants.json')));
  const rock = await benchmark.bakeRock();
  const wind = await bakeWind(device, await benchmark.module('bake_wind'));
  const results = [];

  // Skip ropes, flags and trees if the browser lacks the WGSL feature their shaders require.
  const hasScratch = navigator.gpu.wgslLanguageFeatures?.has('unrestricted_pointer_parameters') ?? false;
  const effects = EFFECTS.filter(({ shader }) => hasScratch || !benchmark.constants[shader]);
  for (const entry of [...effects, ...GRIDS]) {
    status.textContent = `Measuring on ${gpu}: ${entry.name}`;
    const count = entry.count ?? entry.size ** 2;
    const result = { name: entry.name, count, ...await (entry.size ? benchmark.grid(entry) : benchmark.effect(entry, rock, wind)) };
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
