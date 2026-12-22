// Run the ocean demo in WebGPU. Generate the WGSL files in `demo/generated/` with
// `cargo run --example link_demo` before serving the page.

import { GpuTimer, SCRATCH_FEATURE, fail, loadConstants, loadShader, loading, openDevice } from './common.js';

const canvas = document.querySelector('#view');
const controls = document.querySelector('#controls');
const embedded = document.documentElement.classList.contains('embed');

// Match `ocean_scene.wesl`.
const POINTS = 256;
const TILES = 3;
const REPEAT_TIME = 1200;
const FOAM_CELLS = 512;
const SCENE_BYTES = 64;
const VIEW_BYTES = 176;

// Match `ocean_hull.wesl` and `ocean_objects.wesl`. The boat consists of 5 sheets and 9 boxes.
const BARRELS = 7;
const OBJECT_BYTES = 64;
const BOAT_INSTANCES = 14;
const SHEET_VERTICES = 48 * 16 * 6;

// Match the rings of patches in `ocean_draw.wesl`. The outermost ring reaches 33 km.
const PATCH_CELLS = 8;
const RINGS = 12;
const PATCHES = RINGS * 16 * 16;

const SAMPLES = 4;
const MAX_FRAME_DT = 1 / 30;
const WIND_DIRECTION = [0.80, 0.60];

// Return the triangles of one square patch, as indices into its rows of points.
function patchIndices() {
  const row = PATCH_CELLS + 1;
  const indices = [];
  for (let z = 0; z < PATCH_CELLS; z++) {
    for (let x = 0; x < PATCH_CELLS; x++) {
      const i = z * row + x;
      indices.push(i, i + row, i + 1, i + 1, i + row, i + row + 1);
    }
  }
  return new Uint16Array(indices);
}

async function main() {
  if (navigator.gpu && !navigator.gpu.wgslLanguageFeatures?.has(SCRATCH_FEATURE)) {
    fail(`The ocean needs a browser with the WGSL feature ${SCRATCH_FEATURE}.`);
  }
  const { device, timed, isLost } = await openDevice();
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const linearFormat = `${format}-srgb`;
  context.configure({ device, format, viewFormats: [linearFormat], alphaMode: 'opaque' });

  const names = ['ocean_waves', 'ocean_shrink', 'ocean_float', 'ocean_camera', 'ocean_foam', 'ocean_draw', 'ocean_objects'];
  const [constants, waves, shrink, float, camera, foam, draw, objects] = await Promise.all([
    loadConstants(),
    ...names.map((name) => loadShader(device, name)),
  ]);

  // Wave setup and the row and column transforms share a layout and bind group.
  const wavesLayout = device.createBindGroupLayout({
    entries: [
      { buffer: { type: 'uniform' } },
      { buffer: { type: 'storage' } },
      { buffer: { type: 'storage' } },
      ...['rgba32float', 'rgba16float', 'rgba16float'].map((textureFormat) => (
        { storageTexture: { access: 'write-only', format: textureFormat, viewDimension: '2d-array' } }
      )),
    ].map((entry, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, ...entry })),
  });

  // Both shader stages share these bindings. The shader interpolates the 32-bit
  // displacement samples itself.
  const both = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
  const drawLayout = device.createBindGroupLayout({
    entries: [
      { buffer: { type: 'uniform' } },
      { buffer: { type: 'read-only-storage' } },
      { texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
      { texture: { viewDimension: '2d-array' } },
      { texture: { viewDimension: '2d-array' } },
      { texture: {} },
      { sampler: {} },
      { buffer: { type: 'read-only-storage' } },
    ].map((entry, binding) => ({ binding, visibility: both, ...entry })),
  });
  const objectsLayout = device.createBindGroupLayout({
    entries: ['uniform', 'read-only-storage', 'read-only-storage'].map((type, binding) => (
      { binding, visibility: both, buffer: { type } }
    )),
  });
  const floatLayout = device.createBindGroupLayout({
    entries: [
      { buffer: { type: 'uniform' } },
      { buffer: { type: 'storage' } },
      { texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
      { texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
    ].map((entry, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, ...entry })),
  });
  const pipelineLayout = (layout) => device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const compute = (module, entryPoint, layout = 'auto', extra = {}) => device.createComputePipelineAsync({
    label: entryPoint,
    layout,
    compute: { module, entryPoint, constants: extra },
  });
  const render = (module, layout, vertex, fragment, depthCompare, depthWriteEnabled) => device.createRenderPipelineAsync({
    label: vertex,
    layout: pipelineLayout(layout),
    vertex: { module, entryPoint: vertex },
    fragment: { module, entryPoint: fragment, targets: [{ format: linearFormat }] },
    depthStencil: { format: 'depth32float', depthCompare, depthWriteEnabled },
    multisample: { count: SAMPLES },
  });
  const wavePass = (entryPoint) => compute(waves, entryPoint, pipelineLayout(wavesLayout), constants.ocean_waves);
  const [
    startWaves, addRows, addColumns, shrinkDisplacement, shrinkSurface, stepBoat, stepBarrels, placeCamera, stepFoam,
    sky, water, boat, barrels,
  ] = await Promise.all([
    wavePass('start_waves'),
    wavePass('add_rows'),
    wavePass('add_columns'),
    compute(shrink, 'shrink_displacement'),
    compute(shrink, 'shrink_surface'),
    compute(float, 'step_boat', pipelineLayout(floatLayout)),
    compute(float, 'step_barrels', pipelineLayout(floatLayout)),
    compute(camera, 'place_camera'),
    compute(foam, 'step_foam'),
    render(draw, drawLayout, 'sky_vertex', 'paint_sky', 'always', false),
    render(draw, drawLayout, 'water_vertex', 'paint_water', 'greater', true),
    render(objects, objectsLayout, 'boat_vertex', 'paint_object', 'greater', true),
    render(objects, objectsLayout, 'barrel_vertex', 'paint_object', 'greater', true),
  ]);

  const buffer = (label, size, usage) => device.createBuffer({ label, size, usage });
  const sceneBuffer = buffer('scene', SCENE_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  const viewBuffer = buffer('view', VIEW_BYTES, GPUBufferUsage.STORAGE);
  const objectBuffer = buffer('objects', (1 + BARRELS) * OBJECT_BYTES, GPUBufferUsage.STORAGE);
  const starts = buffer('starts', TILES * POINTS * POINTS * 16, GPUBufferUsage.STORAGE);
  const sums = buffer('sums', TILES * POINTS * POINTS * 32, GPUBufferUsage.STORAGE);

  // Give each surface texture a chain of smaller copies down to one texel per tile.
  const levels = Math.log2(POINTS) + 1;
  const surfaceTexture = (label, textureFormat) => device.createTexture({
    label,
    size: [POINTS, POINTS, TILES],
    format: textureFormat,
    mipLevelCount: levels,
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  });

  // Keep both frames so floating objects can estimate water velocity from the change in
  // displacement.
  const displacements = [0, 1].map((i) => surfaceTexture(`displacement ${i}`, 'rgba32float'));
  const slopes = surfaceTexture('slopes', 'rgba16float');
  const details = surfaceTexture('details', 'rgba16float');
  const oneLevel = (texture, baseMipLevel) => texture.createView({ dimension: '2d-array', baseMipLevel, mipLevelCount: 1 });
  const all = (texture) => texture.createView({ dimension: '2d-array' });
  const foamTextures = [0, 1].map((i) => device.createTexture({
    label: `foam ${i}`,
    size: [FOAM_CELLS, FOAM_CELLS],
    format: 'rgba16float',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  }));
  const repeating = device.createSampler({
    addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: 8,
  });

  const group = (layout, resources) => device.createBindGroup({
    layout,
    entries: resources.map((resource, binding) => (
      { binding: resource.at ?? binding, resource: resource.use ?? (resource instanceof GPUBuffer ? { buffer: resource } : resource) }
    )),
  });

  // Alternate between two textures for displacement and two for foam. Select bind group
  // `now` to write this frame's results while keeping the previous frame available.
  const wavesGroups = displacements.map((displacement) => group(wavesLayout, [
    sceneBuffer, starts, sums, oneLevel(displacement, 0), oneLevel(slopes, 0), oneLevel(details, 0),
  ]));
  const shrinkGroups = displacements.map((displacement) => {
    const steps = [];
    for (let level = 1; level < levels; level++) {
      const add = (pipeline, texture, at) => steps.push({
        pipeline,
        cells: POINTS >> level,
        group: group(pipeline.getBindGroupLayout(0), [oneLevel(texture, level - 1), { at, use: oneLevel(texture, level) }]),
      });
      add(shrinkDisplacement, displacement, 1);
      add(shrinkSurface, slopes, 2);
      add(shrinkSurface, details, 2);
    }
    return steps;
  });
  const floatGroups = [0, 1].map((now) => group(floatLayout, [
    sceneBuffer, objectBuffer, all(displacements[1 - now]), all(displacements[now]),
  ]));
  const cameraGroups = displacements.map((displacement) => group(placeCamera.getBindGroupLayout(0), [
    sceneBuffer, viewBuffer, all(displacement), objectBuffer,
  ]));
  const foamGroups = [0, 1].map((now) => group(stepFoam.getBindGroupLayout(0), [
    sceneBuffer, viewBuffer, all(slopes), all(details), repeating, foamTextures[1 - now].createView(), foamTextures[now].createView(),
  ]));
  const drawGroups = [0, 1].map((now) => group(drawLayout, [
    sceneBuffer, viewBuffer, all(displacements[now]), all(slopes), all(details), foamTextures[now].createView(), repeating, objectBuffer,
  ]));
  const objectsGroup = group(objectsLayout, [sceneBuffer, viewBuffer, objectBuffer]);
  let now = 0;

  const indices = patchIndices();
  const indexBuffer = buffer('patch', indices.byteLength, GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
  device.queue.writeBuffer(indexBuffer, 0, indices);

  const timer = timed ? new GpuTimer(device) : null;
  controls.addEventListener('submit', (event) => event.preventDefault());
  controls.addEventListener('change', () => timer?.reset());
  const showSpeed = () => { controls.speed.value = `${controls.wind.value} m/s`; };
  controls.wind.addEventListener('input', showSpeed);
  showSpeed();

  // Turn the camera by dragging. In an embedded demo the wheel scrolls the page.
  const look = { yaw: 0.45, pitch: 0.2, distance: 14 };
  const limit = (value, low, high) => Math.min(Math.max(value, low), high);
  canvas.addEventListener('pointerdown', (event) => canvas.setPointerCapture(event.pointerId));
  canvas.addEventListener('pointermove', (event) => {
    if (!canvas.hasPointerCapture(event.pointerId)) return;
    look.yaw -= event.movementX * 0.005;
    look.pitch = limit(look.pitch + event.movementY * 0.004, 0.02, 1.4);
  });
  if (!embedded) {
    canvas.addEventListener('wheel', (event) => {
      event.preventDefault();
      look.distance = limit(look.distance * Math.exp(event.deltaY * 0.001), 6, 120);
    }, { passive: false });
  }

  // Steer with the arrow keys or WASD. Clear held keys when the window loses focus.
  const STEERING = {
    ArrowUp: 'ahead', KeyW: 'ahead', ArrowDown: 'back', KeyS: 'back', ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right',
  };
  const held = new Set();
  const helm = { throttle: 0, rudder: 0, idleSeconds: Infinity };
  addEventListener('keydown', (event) => {
    const movesSlider = event.target === controls.wind && event.code.startsWith('Arrow');
    if (!STEERING[event.code] || movesSlider || event.ctrlKey || event.metaKey || event.altKey) return;
    event.preventDefault();
    held.add(event.code);
  });
  addEventListener('keyup', (event) => held.delete(event.code));
  addEventListener('blur', () => held.clear());

  // Adjust throttle and steering gradually. Cruise in a wide circle at startup and
  // after more than 8 seconds without steering input.
  function steer(dt) {
    const wants = (direction) => Number([...held].some((code) => STEERING[code] === direction));
    helm.idleSeconds = held.size > 0 ? 0 : helm.idleSeconds + dt;
    const cruising = helm.idleSeconds > 8;
    const throttle = cruising ? 0.35 : wants('ahead') - 0.5 * wants('back');
    const rudder = cruising ? 0.035 : 0.5 * (wants('right') - wants('left'));
    helm.throttle += limit(throttle - helm.throttle, -1.5 * dt, 1.5 * dt);
    helm.rudder += limit(rudder - helm.rudder, -1.2 * dt, 1.2 * dt);
  }

  // Match the field order of `OceanScene` in `ocean_scene.wesl`.
  const scene = new ArrayBuffer(SCENE_BYTES);
  const floats = new Float32Array(scene);
  const integers = new Uint32Array(scene);
  let time = 0;
  let wind = Number(controls.wind.value);
  let cloudDrift = 0;
  function writeScene(dt, frame) {
    const t = limit((wind - 8) / 18, 0, 1);
    const storm = t * t * (3 - 2 * t);
    floats.set([wind * WIND_DIRECTION[0], wind * WIND_DIRECTION[1], time, dt], 0);
    floats.set([look.yaw, look.pitch, look.distance, canvas.width / canvas.height], 4);
    floats.set([1.15 + 0.25 * storm, storm], 8);
    integers.set([Number(controls.foam.checked), frame], 10);
    floats.set([cloudDrift * WIND_DIRECTION[0], cloudDrift * WIND_DIRECTION[1], helm.throttle, helm.rudder], 12);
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
    colour = device.createTexture({ ...target, format: linearFormat });
    depth = device.createTexture({ ...target, format: 'depth32float' });
  }

  // Frame 0 puts everything back to its start.
  let frame = 0;
  let isFirst = true;
  controls.restart.addEventListener('click', () => { frame = 0; });
  let last = performance.now();
  let shown = last;
  let frames = 0;
  let visible = true;
  new IntersectionObserver((entries) => { visible = entries.at(-1).isIntersecting; }).observe(canvas);
  function tick(clock) {
    if (isLost()) return;

    // Pause while an embedded demo is scrolled out of view.
    if (!visible) {
      shown = clock;
      frames = 0;
      requestAnimationFrame(tick);
      return;
    }
    const dt = limit((clock - last) / 1000, 0.001, MAX_FRAME_DT);
    last = clock;
    now = 1 - now;
    fitCanvas();
    steer(dt);
    time = (time + dt) % REPEAT_TIME;

    // Ease the wind towards the slider, so the sea builds up instead of jumping.
    const goal = Number(controls.wind.value);
    const windChanges = wind !== goal || frame === 0;
    wind += limit(goal - wind, -4 * dt, 4 * dt);
    cloudDrift += 0.0012 * wind * dt;
    writeScene(dt, frame);

    const encoder = device.createCommandEncoder();
    const physics = encoder.beginComputePass({ timestampWrites: timer?.writes(0) });
    const run = (pipeline, bindings, ...workgroups) => {
      physics.setPipeline(pipeline);
      physics.setBindGroup(0, bindings);
      physics.dispatchWorkgroups(...workgroups);
    };
    if (windChanges) run(startWaves, wavesGroups[now], POINTS / 8, POINTS / 8, TILES);
    run(addRows, wavesGroups[now], POINTS, TILES);
    run(addColumns, wavesGroups[now], POINTS, TILES);
    for (const { pipeline, cells, group: bindings } of shrinkGroups[now]) {
      run(pipeline, bindings, Math.ceil(cells / 8), Math.ceil(cells / 8), TILES);
    }
    run(stepBoat, floatGroups[now], 1);
    run(stepBarrels, floatGroups[now], 1);
    run(placeCamera, cameraGroups[now], 1);
    run(stepFoam, foamGroups[now], FOAM_CELLS / 8, FOAM_CELLS / 8);
    physics.end();

    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: colour.createView(),
        resolveTarget: context.getCurrentTexture().createView({ format: linearFormat }),
        loadOp: 'clear',
        storeOp: 'discard',
      }],

      // Reversed depth runs from 1 at the near plane towards 0 at infinity.
      depthStencilAttachment: { view: depth.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
      timestampWrites: timer?.writes(2),
    });
    pass.setBindGroup(0, drawGroups[now]);
    pass.setPipeline(sky);
    pass.draw(3);
    pass.setBindGroup(0, objectsGroup);
    pass.setPipeline(boat);
    pass.draw(SHEET_VERTICES, BOAT_INSTANCES);
    if (controls.barrels.checked) {
      pass.setPipeline(barrels);
      pass.draw(SHEET_VERTICES, BARRELS);
    }
    pass.setBindGroup(0, drawGroups[now]);
    pass.setPipeline(water);
    pass.setIndexBuffer(indexBuffer, 'uint16');
    pass.drawIndexed(indices.length, PATCHES);
    pass.end();
    timer?.resolve(encoder);
    device.queue.submit([encoder.finish()]);
    timer?.collect();

    // Hide the spinner once the GPU finishes drawing the first frame.
    if (isFirst) device.queue.onSubmittedWorkDone().then(() => loading.remove());
    isFirst = false;

    // Refresh the displayed frame rate and pass timings about twice per second.
    frame++;
    frames++;
    if (clock - shown > 500) {
      document.querySelector('#fps').textContent = Math.round((frames * 1000) / (clock - shown));
      for (const name of ['physics', 'drawing']) {
        const value = timer?.median(name);
        document.querySelector(`#${name}`).textContent = value >= 0 ? `${value.toFixed(1)} ms` : 'unknown';
      }
      shown = clock;
      frames = 0;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

main().catch((error) => {
  loading.remove();
  document.querySelector('#message').textContent ||= error.message;
  console.error(error);
});
