// Run the Gale examples in WebGPU. Generate the WGSL files in `demo/generated/` with
// `cargo run --example link_demo` before serving the page.

const canvas = document.querySelector('#view');
const controls = document.querySelector('#controls');
const message = document.querySelector('#message');

// Each effect names the compute entry point that updates its buffer and the binding
// that reads it in `draw.wesl`. Set `stride` to the size in bytes of one array element
// in the effect's shader.
//
// Draw one instance per element. `count` gives the total number of elements and
// `perGroup` gives the number updated by one workgroup. Effects marked `scratch`
// require the WGSL feature `unrestricted_pointer_parameters` to share workgroup memory.
const EFFECTS = {
  grass: { entry: 'step_grass', stride: 16, binding: 1, count: () => Number(controls.blades.value), perGroup: 64, vertices: 7 },
  leaves: { entry: 'step_leaves', stride: 48, binding: 2, count: () => 4000, perGroup: 64, vertices: 6 },
  sparks: { entry: 'step_sparks', stride: 32, binding: 3, count: () => 6000, perGroup: 64, vertices: 6 },
  rain: { entry: 'step_rain', stride: 32, binding: 4, count: () => 20000, perGroup: 64, vertices: 6 },
  ropes: { entry: 'step_ropes', stride: 32, binding: 5, count: () => 17 * 32, perGroup: 32, vertices: 6, scratch: true },
  hair: { entry: 'step_hair', stride: 32, binding: 6, count: () => 1500 * 12, perGroup: 64 * 12, vertices: 6 },
  ferns: { entry: 'step_ferns', stride: 32, binding: 7, count: () => 80 * 9, perGroup: 64, vertices: 48 },
  trees: { entry: 'step_trees', stride: 64, binding: 8, count: () => 6 * 32, perGroup: 32, vertices: 54, scratch: true },
  flag: { entry: 'step_flag', stride: 32, binding: 9, count: () => 32 * 16, perGroup: 512, vertices: 6, scratch: true },
};
const SCRATCH_FEATURE = 'unrestricted_pointer_parameters';
const SCENE_BYTES = 208;
const SAMPLES = 4;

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
  context.configure({ device, format, alphaMode: 'opaque' });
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
  const constants = await loadConstants();
  const stepPipeline = async (name) => device.createComputePipelineAsync({
    label: name,
    layout: 'auto',
    compute: { module: await loadShader(device, name), entryPoint: EFFECTS[name].entry, constants: constants[name] },
  });
  const [ground, capsule, stand, grass, leaves, sparks, rain, ropes, hair, ferns, trees, flag] = await Promise.all([
    drawPipeline('ground_vertex'),
    drawPipeline('capsule_vertex'),
    drawPipeline('stand_vertex'),
    drawPipeline('grass_vertex', 'triangle-strip'),
    drawPipeline('leaf_vertex'),
    drawPipeline('spark_vertex', 'triangle-list', true),
    drawPipeline('rain_vertex', 'triangle-list', true),
    drawPipeline('rope_vertex'),
    drawPipeline('hair_vertex'),
    drawPipeline('fern_vertex'),
    drawPipeline('tree_vertex'),
    drawPipeline('flag_vertex'),
  ]);
  const drawings = { grass, leaves, sparks, rain, ropes, hair, ferns, trees, flag };

  // Switch off the effects that this browser cannot run.
  const hasScratch = navigator.gpu.wgslLanguageFeatures?.has(SCRATCH_FEATURE) ?? false;
  const supported = Object.keys(EFFECTS).filter((name) => {
    if (!EFFECTS[name].scratch || hasScratch) return true;
    controls[name].checked = false;
    controls[name].disabled = true;
    controls[name].setAttribute('aria-describedby', 'notice');
    document.querySelector('#notice').textContent = `Ropes, trees and the flag need a browser with the WGSL feature ${SCRATCH_FEATURE}.`;
    return false;
  });
  const steps = {};
  await Promise.all(supported.map(async (name) => { steps[name] = await stepPipeline(name); }));

  const sceneGroup = (pipeline) => device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: sceneBuffer } }],
  });
  const groundGroup = sceneGroup(ground);
  const capsuleGroup = sceneGroup(capsule);
  const standGroup = sceneGroup(stand);

  // Simulation and drawing share a buffer for each effect. A zeroed buffer starts
  // plants at rest and ropes, hair and the flag straight. Particles with zero lifetime
  // spawn on the first update.
  const states = {};
  function resize(name) {
    const { stride, binding, count } = EFFECTS[name];
    states[name]?.buffer.destroy();
    const items = count();
    const buffer = device.createBuffer({ label: name, size: items * stride, usage: GPUBufferUsage.STORAGE });
    const group = (pipeline, slot) => device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: sceneBuffer } },
        { binding: slot, resource: { buffer } },
      ],
    });
    states[name] = { items, buffer, step: group(steps[name], 1), draw: group(drawings[name], binding) };
  }
  supported.forEach(resize);

  const timer = timed ? new GpuTimer(device) : null;
  controls.addEventListener('submit', (event) => event.preventDefault());
  controls.addEventListener('change', (event) => {
    if (event.target.name === 'blades') resize('grass');

    // Reset the effect when it resumes because the capsule may have moved.
    if (event.target.checked) resize(event.target.name);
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

  // Match the field order and alignment of `Scene` in `scene.wesl`. The two views let
  // us write integers and floats into the same buffer without converting between them.
  const scene = new ArrayBuffer(SCENE_BYTES);
  const floats = new Float32Array(scene);
  const integers = new Uint32Array(scene);
  const drift = [0, 0, 0];
  const period = 64;
  function writeScene(dt, frame) {
    const projection = perspective(fov, canvas.width / canvas.height, 0.1, 100);
    floats.set(multiply(projection, camera.matrix), 0);
    floats.set([...eye, dt], 16);
    floats.set([walker.x, 0.3, walker.z, 0.3], 20);
    floats.set([walker.x, 1.1, walker.z], 24);
    integers[27] = frame;
    floats.set([walker.vx, 0, walker.vz], 28);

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
    device.queue.writeBuffer(sceneBuffer, 0, scene);
  }

  let colour;
  let depth;
  function fitCanvas() {
    const largest = Math.max(canvas.clientWidth, canvas.clientHeight, 1);
    const scale = Math.min(devicePixelRatio, 2, device.limits.maxTextureDimension2D / largest);
    const width = Math.max(1, Math.floor(canvas.clientWidth * scale));
    const height = Math.max(1, Math.floor(canvas.clientHeight * scale));
    if (colour && canvas.width === width && canvas.height === height) return;
    canvas.width = width;
    canvas.height = height;
    colour?.destroy();
    depth?.destroy();
    const target = { size: [width, height], sampleCount: SAMPLES, usage: GPUTextureUsage.RENDER_ATTACHMENT };
    colour = device.createTexture({ ...target, format });
    depth = device.createTexture({ ...target, format: 'depth24plus' });
  }

  let frame = 0;
  let last = performance.now();
  let shown = last;
  let frames = 0;
  function tick(now) {
    if (lost) return;

    // Clamp the step to 1 ms through 1/30 s. After a long pause the simulation slows
    // down instead of taking one large step.
    const dt = Math.min(Math.max((now - last) / 1000, 0.001), 1 / 30);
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
    writeScene(dt, frame);

    const active = supported.filter((name) => name === 'grass' || controls[name].checked);
    const encoder = device.createCommandEncoder();
    const physics = encoder.beginComputePass({ timestampWrites: timer?.writes(0) });
    for (const name of active) {
      physics.setPipeline(steps[name]);
      physics.setBindGroup(0, states[name].step);
      physics.dispatchWorkgroups(Math.ceil(states[name].items / EFFECTS[name].perGroup));
    }
    physics.end();

    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: colour.createView(),
        resolveTarget: context.getCurrentTexture().createView(),
        clearValue: { r: 0.6, g: 0.72, b: 0.82, a: 1 },
        loadOp: 'clear',
        storeOp: 'discard',
      }],
      depthStencilAttachment: { view: depth.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'discard' },
      timestampWrites: timer?.writes(2),
    });
    const draw = (pipeline, group, vertices, instances = 1, firstInstance = 0) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.draw(vertices, instances, 0, firstInstance);
    };
    draw(ground, groundGroup, 6);
    draw(capsule, capsuleGroup, 24 * 17 * 6);

    // Draw transparent effects last, over everything solid. The stand's first part is the
    // flagpole and the other three carry the ropes.
    if (active.includes('flag')) draw(stand, standGroup, 6, 1);
    if (active.includes('ropes')) draw(stand, standGroup, 6, 3, 1);
    const isTransparent = (name) => name === 'sparks' || name === 'rain';
    const order = [...active.filter((name) => !isTransparent(name)), ...active.filter(isTransparent)];
    for (const name of order) draw(drawings[name], states[name].draw, EFFECTS[name].vertices, states[name].items);
    pass.end();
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
