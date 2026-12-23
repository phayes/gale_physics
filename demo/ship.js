// Run the ship demo in WebGPU. Generate the WGSL files in `demo/generated/` with
// `cargo run --example link_demo` before serving the page. The files in `demo/ship/` come
// from `misc/tall_ship/pack_demo.py`.

import {
  GpuTimer, SCRATCH_FEATURE, drawingTargets, fail, limit, loadConstants, loadShader, openDevice, orbit, runFrames, showFailure,
} from './common.js';
import { REPEAT_TIME, SCENE_BYTES, VIEW_BYTES, bindGroup, computeMaker, createSea } from './sea.js';
import { bakeWind } from './wind.js';

const canvas = document.querySelector('#view');
const controls = document.querySelector('#controls');

const SAMPLES = 4;
const MAX_FRAME_DT = 1 / 30;
const SHADOW_SIZE = 2048;

// Number of force exchanges per frame between sails and spars. Match `ship_state.wesl`.
const EXCHANGES = 2;
const SPARS = 26;
const SHIP_BYTES = 1008;
const FIRST_SET = 72;
const LAST_SET = 120;

// Wrap the drift after one repeat of the wind pattern, measured in metres.
// Keep this equal to `gust_period` in `ocean_scene.wesl` to avoid a sudden shift.
const GUST_PERIOD = 512;

// Milliseconds between updates of the speed and heading on the page.
const LOG_INTERVAL = 250;
const KNOTS_PER_METRE_PER_SECOND = 3600 / 1852;

// Vertex count for drawing the largest sail grid.
const SHEET_VERTICES = 22 * 21 * 6;

// Starting speed in m/s and course in radians, about the y axis from +z towards +x.
const START_SPEED = 4;
const COURSE = 0;

// Decompress the ship data and use the offsets in `ship.json` to read each named buffer.
async function loadShip() {
  const [info, packed] = await Promise.all([fetch('ship/ship.json'), fetch('ship/ship.bin.gz')]);
  if (!info.ok || !packed.ok) fail('The files of the ship are missing from demo/ship/.');
  const { sections, draws, layers } = await info.json();
  const data = await new Response(packed.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  const section = (name) => new Uint8Array(data, sections[name].offset, sections[name].size);
  return { sections, draws, layers, section };
}

// Load the images and build texture layers at progressively smaller sizes for distant views.
async function loadTextures(device, layers) {
  const compute = computeMaker(device);
  const module = await loadShader(device, 'ship_textures');
  const picture = async (name) => {
    const response = await fetch(`ship/${name}.webp`);
    if (!response.ok) fail(`ship/${name}.webp is missing.`);
    const image = await createImageBitmap(await response.blob(), { colorSpaceConversion: 'none' });
    const size = [image.width, image.height];
    const texture = device.createTexture({
      label: name,
      size,
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    device.queue.copyExternalImageToTexture({ source: image }, { texture }, size);
    image.close();
    return texture;
  };
  const names = ['small_colour', 'small_normal', 'small_rough', 'hull_colour', 'hull_normal', 'hull_rough', 'cloth_colour'];
  const pictures = Object.fromEntries(await Promise.all(names.map(async (name) => [name, await picture(name)])));
  const shrink = await compute(module, 'shrink');

  const encoder = device.createCommandEncoder();
  const pack = async (entryPoint, sources, [width, height, count], columns) => {
    const levels = Math.log2(Math.max(width, height)) - 1;
    const texture = device.createTexture({
      label: entryPoint,
      size: [width, height, count],
      format: 'rgba8unorm',
      mipLevelCount: levels,
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const level = (baseMipLevel) => texture.createView({ dimension: '2d-array', baseMipLevel, mipLevelCount: 1 });
    const first = await compute(module, entryPoint, 'auto', { columns });
    const pass = encoder.beginComputePass();
    pass.setPipeline(first);
    pass.setBindGroup(0, bindGroup(device, first.getBindGroupLayout(0), [...sources, { at: 3, use: level(0) }]));
    pass.dispatchWorkgroups(width / 8, height / 8, count);
    pass.setPipeline(shrink);
    for (let i = 1; i < levels; i++) {
      pass.setBindGroup(0, bindGroup(device, shrink.getBindGroupLayout(0), [{ at: 3, use: level(i) }, { at: 4, use: level(i - 1) }]));
      pass.dispatchWorkgroups(Math.ceil((width >> i) / 8), Math.ceil((height >> i) / 8), count);
    }
    pass.end();
    return texture;
  };
  const view = (name) => pictures[name].createView();
  const colours = (part, rough = `${part}_rough`) => [{ at: 0, use: view(`${part}_colour`) }, { at: 2, use: view(rough) }];
  const surfaces = (part) => [{ at: 1, use: view(`${part}_normal`) }, { at: 2, use: view(`${part}_rough`) }];
  const packed = {
    smallColours: await pack('pack_colours', colours('small'), [512, 512, layers.small], 5),
    smallSurfaces: await pack('pack_surfaces', surfaces('small'), [512, 512, layers.small], 5),
    hullColours: await pack('pack_colours', colours('hull'), [4096, 2048, 1], 1),
    hullSurfaces: await pack('pack_surfaces', surfaces('hull'), [2048, 1024, 1], 1),

    // The cloth shader ignores roughness, so cloth needs no roughness map.
    clothColours: await pack('pack_colours', colours('cloth', 'cloth_colour'), [1024, 1024, layers.cloth], 3),
  };
  device.queue.submit([encoder.finish()]);
  device.queue.onSubmittedWorkDone().then(() => Object.values(pictures).forEach((texture) => texture.destroy()));
  return packed;
}

// Show the ship's speed and heading. The simulation stays on the GPU, so copy its result back a
// few times per second without waiting for it. Call `copy` before submitting a frame and `show`
// after.
class ShipLog {
  constructor(device, shipBuffer) {
    this.shipBuffer = shipBuffer;
    this.readback = device.createBuffer({ size: 64, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.idle = true;
    this.last = -Infinity;
  }

  copy(encoder) {
    this.copied = this.idle && performance.now() - this.last >= LOG_INTERVAL;
    if (this.copied) encoder.copyBufferToBuffer(this.shipBuffer, 0, this.readback, 0, 64);
  }

  async show() {
    if (!this.copied) return;
    this.idle = false;
    this.last = performance.now();
    try {
      // The hull's state comes first in `Ship`: position, orientation, then velocity.
      await this.readback.mapAsync(GPUMapMode.READ);
      const state = new Float32Array(this.readback.getMappedRange().slice(0));
      this.readback.unmap();
      const [x, y, z, w] = state.subarray(4, 8);
      const bow = [2 * (x * z + w * y), 1 - 2 * (x * x + y * y)];
      const speed = (state[8] * bow[0] + state[10] * bow[1]) / Math.hypot(...bow);

      // +x points to port, so a turn towards it lowers the compass heading.
      const degrees = Math.round((-Math.atan2(...bow) * 180) / Math.PI);

      // Adding zero turns a rounded -0 into 0.
      const knots = Math.round(10 * speed * KNOTS_PER_METRE_PER_SECOND) / 10 + 0;
      document.querySelector('#knots').textContent = `${knots.toFixed(1)} knots`;
      document.querySelector('#heading').textContent = `${(degrees + 360) % 360}°`;
    } catch (error) {
      console.warn('Could not read the speed and heading.', error);
    } finally {
      this.idle = true;
    }
  }
}

async function main() {
  if (navigator.gpu && !navigator.gpu.wgslLanguageFeatures?.has(SCRATCH_FEATURE)) {
    fail(`The ship needs a browser with the WGSL feature ${SCRATCH_FEATURE}.`);
  }
  const { device, timed, isLost } = await openDevice();
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const linearFormat = `${format}-srgb`;
  context.configure({ device, format, viewFormats: [linearFormat], alphaMode: 'opaque' });

  const { STORAGE, UNIFORM, VERTEX, INDEX, COPY_DST, COPY_SRC } = GPUBufferUsage;
  const buffer = (label, size, usage) => device.createBuffer({ label, size, usage });
  const sceneBuffer = buffer('scene', SCENE_BYTES, UNIFORM | COPY_DST);
  const viewBuffer = buffer('view', VIEW_BYTES, STORAGE);
  const names = [
    'ocean_camera', 'ship_float', 'ship_sails', 'ship_press', 'ship_rig', 'ship_ropes', 'ship_foam', 'ship_sea', 'ship_mesh', 'ship_cloth', 'ship_lines', 'bake_wind',
  ];
  const [constants, ship, ...modules] = await Promise.all([loadConstants(), loadShip(), ...names.map((name) => loadShader(device, name))]);
  const [camera, float, sails, press, rig, ropes, foam, seaDraw, mesh, cloth, lines, windBake] = modules;
  const [sea, textures, windEntries] = await Promise.all([
    createSea(device, constants, sceneBuffer), loadTextures(device, ship.layers), bakeWind(device, windBake),
  ]);

  // Copy the ship's buffers to the GPU.
  const upload = (name, usage) => {
    const data = ship.section(name);
    const target = buffer(name, data.byteLength, usage | COPY_DST);
    device.queue.writeBuffer(target, 0, data);
    return target;
  };
  const stored = {};
  for (const name of [
    'bodies', 'cloth', 'sheets', 'pins', 'joints', 'tethers', 'solid_ropes', 'rope_points', 'rope_segments', 'hull_widths', 'hull_parts', 'cloth_uvs', 'instances',
  ]) stored[name] = upload(name, STORAGE);
  const passes = upload('passes', UNIFORM);
  const vertexBuffer = upload('vertices', VERTEX);
  const indexBuffer = upload('indices', INDEX);
  const count = (name) => ship.sections[name].count;
  const shipBuffer = buffer('ship', SHIP_BYTES, STORAGE | COPY_DST | COPY_SRC);
  const shipLog = new ShipLog(device, shipBuffer);
  const pulls = buffer('pulls', count('pins') * 16, STORAGE | COPY_DST);
  const places = buffer('rope places', count('rope_points') * 16, STORAGE);
  const waters = buffer('waters', count('hull_parts') * 64, STORAGE);
  const missing = buffer('missing', 4, STORAGE);

  // Restore the original rig and sails and start the ship moving along its initial course.
  function resetShip() {
    device.queue.writeBuffer(stored.bodies, 0, ship.section('bodies'));
    device.queue.writeBuffer(stored.cloth, 0, ship.section('cloth'));
    device.queue.writeBuffer(pulls, 0, new Uint8Array(pulls.size));

    // Match the field order of `Ship` in `ship_state.wesl`.
    const start = new Float32Array(SHIP_BYTES / 4);
    const state = [0, -0.95, 0, 0, 0, Math.sin(COURSE / 2), 0, Math.cos(COURSE / 2), START_SPEED * Math.sin(COURSE), 0, START_SPEED * Math.cos(COURSE)];
    start.set(state, 0);
    start.set(state, 16);
    start.set([COURSE, 0, 1, 1], 40);
    start.fill(1, FIRST_SET, LAST_SET);
    device.queue.writeBuffer(shipBuffer, 0, start);
  }

  // Everything on the ship shares these textures and samplers.
  const { VERTEX: vertexStage, FRAGMENT: fragmentStage } = GPUShaderStage;
  const lookLayout = device.createBindGroupLayout({
    entries: [
      { texture: { sampleType: 'depth' } },
      { sampler: { type: 'comparison' } },
      { sampler: {} },
      { texture: { viewDimension: '2d-array' } },
      { texture: { viewDimension: '2d-array' } },
      { texture: {} },
      { texture: {} },
      { texture: { viewDimension: '2d-array' } },
    ].map((entry, binding) => ({ binding, visibility: fragmentStage, ...entry })),
  });

  // Pass the binding numbers for read-only storage buffers. Binding 0 holds the scene.
  const storageLayout = (bindings) => device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: vertexStage | fragmentStage, buffer: { type: 'uniform' } },
      ...bindings.map((binding) => ({ binding, visibility: vertexStage | fragmentStage, buffer: { type: 'read-only-storage' } })),
    ],
  });
  const seaLayout = sea.drawLayout([{ buffer: { type: 'read-only-storage' } }, { buffer: { type: 'read-only-storage' } }]);
  const meshLayout = storageLayout([1, 2, 3, 4, 5, 6]);
  const clothLayout = storageLayout([1, 2, 5, 6, 7]);
  const linesLayout = storageLayout([1, 2, 3, 4]);

  const blend = {
    color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' },
    alpha: { srcFactor: 'one', dstFactor: 'one' },
  };
  const render = (module, layouts, vertex, fragment, { buffers, depthCompare = 'greater', depthWriteEnabled = true, blend: mixing } = {}) => (
    device.createRenderPipelineAsync({
      label: vertex,
      layout: device.createPipelineLayout({ bindGroupLayouts: layouts }),
      vertex: { module, entryPoint: vertex, buffers },
      fragment: { module, entryPoint: fragment, targets: [{ format: linearFormat, blend: mixing }] },
      depthStencil: { format: 'depth32float', depthCompare, depthWriteEnabled },
      multisample: { count: SAMPLES },
    })
  );
  const shadow = (module, layout, vertex, buffers) => device.createRenderPipelineAsync({
    label: vertex,
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    vertex: { module, entryPoint: vertex, buffers },
    depthStencil: { format: 'depth32float', depthCompare: 'greater', depthWriteEnabled: true },
  });
  const corners = [{
    arrayStride: 24,
    attributes: [
      { shaderLocation: 0, offset: 0, format: 'snorm16x4' },
      { shaderLocation: 1, offset: 8, format: 'snorm8x4' },
      { shaderLocation: 2, offset: 12, format: 'uint8x4' },
      { shaderLocation: 3, offset: 16, format: 'float32x2' },
    ],
  }];
  const compute = computeMaker(device);
  const [
    sampleWater, stepShip, moveSheets, pressSpars, moveRig, placeRopes, placeCamera, stepFoam,
    sky, water, meshPipeline, clothPipeline, linePipeline, meshShadow, clothShadow, lineShadow,
  ] = await Promise.all([
    compute(float, 'sample_water'),
    compute(float, 'step_ship'),
    compute(sails, 'move_sheet', 'auto', constants.ship_sails),
    compute(press, 'press_spar', 'auto', constants.ship_press),
    compute(rig, 'move_rig', 'auto', constants.ship_rig),
    compute(ropes, 'place_ropes'),
    compute(camera, 'place_camera', 'auto', { bow: 1, target_height: 19, turn_seconds: 5, heave_seconds: 2.5, clearance: 2.5 }),
    compute(foam, 'step_ship_foam'),
    render(seaDraw, [seaLayout], 'sky_vertex', 'paint_sky', { depthCompare: 'always', depthWriteEnabled: false }),
    render(seaDraw, [seaLayout], 'water_vertex', 'paint_water'),
    render(mesh, [meshLayout, lookLayout], 'mesh_vertex', 'paint_mesh', { buffers: corners }),
    render(cloth, [clothLayout, lookLayout], 'cloth_vertex', 'paint_cloth'),
    render(lines, [linesLayout, lookLayout], 'line_vertex', 'paint_line', { depthWriteEnabled: false, blend }),
    shadow(mesh, meshLayout, 'mesh_shadow', corners),
    shadow(cloth, clothLayout, 'cloth_shadow'),
    shadow(lines, linesLayout, 'line_shadow'),
  ]);

  // Use `now` to select this frame's textures and keep the previous waves and foam available.
  const { displacements, slopes, details, repeating } = sea;
  const group = (pipeline, resources) => bindGroup(device, pipeline.getBindGroupLayout(0), resources);
  const at = (binding, use) => ({ at: binding, use });
  const waterGroups = [0, 1].map((now) => group(sampleWater, [
    at(0, sceneBuffer), at(1, shipBuffer), at(20, stored.hull_parts), at(21, waters), at(22, displacements[1 - now]), at(23, displacements[now]),
  ]));
  const shipGroup = group(stepShip, [
    at(0, sceneBuffer), at(1, shipBuffer), at(2, stored.bodies), at(20, stored.hull_parts), at(21, waters),
  ]);
  const sheetsGroup = group(moveSheets, [
    at(0, sceneBuffer), at(1, shipBuffer), at(2, stored.bodies), at(3, stored.cloth), at(4, stored.sheets), at(5, stored.pins), at(6, pulls), at(12, missing), at(14, stored.solid_ropes),
    ...windEntries.map(({ binding, resource }) => at(binding, resource)),
  ]);
  const pressGroup = group(pressSpars, [
    at(0, sceneBuffer), at(1, shipBuffer), at(2, stored.bodies), at(3, stored.cloth), at(4, stored.sheets), at(12, missing), at(14, stored.solid_ropes),
  ]);
  const rigGroup = group(moveRig, [
    at(0, sceneBuffer), at(1, shipBuffer), at(2, stored.bodies), at(5, stored.pins), at(6, pulls),
    at(7, stored.joints), at(8, stored.hull_widths), at(9, passes), at(12, missing), at(13, stored.tethers),
  ]);
  const ropesGroup = group(placeRopes, [
    at(0, sceneBuffer), at(1, shipBuffer), at(2, stored.bodies), at(3, stored.cloth), at(4, stored.sheets), at(5, stored.pins), at(6, pulls),
    at(10, stored.rope_points), at(11, places),
  ]);
  const cameraGroups = displacements.map((displacement) => group(placeCamera, [sceneBuffer, viewBuffer, displacement, shipBuffer]));
  const foamGroups = [0, 1].map((now) => group(stepFoam, [
    sceneBuffer, viewBuffer, slopes, details, repeating, sea.foam[1 - now], sea.foam[now], shipBuffer, stored.hull_widths, displacements[now],
  ]));
  const seaGroups = [0, 1].map((now) => bindGroup(device, seaLayout, [
    sceneBuffer, viewBuffer, displacements[now], slopes, details, sea.foam[now], repeating, shipBuffer, stored.hull_widths,
  ]));
  const shared = [at(0, sceneBuffer), at(1, viewBuffer), at(2, shipBuffer)];
  const meshGroup = bindGroup(device, meshLayout, [
    ...shared, at(3, stored.bodies), at(4, stored.instances), at(5, stored.cloth), at(6, stored.sheets),
  ]);
  const clothGroup = bindGroup(device, clothLayout, [...shared, at(5, stored.cloth), at(6, stored.sheets), at(7, stored.cloth_uvs)]);
  const linesGroup = bindGroup(device, linesLayout, [...shared, at(3, places), at(4, stored.rope_segments)]);

  const shadowMap = device.createTexture({
    label: 'shadow',
    size: [SHADOW_SIZE, SHADOW_SIZE],
    format: 'depth32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  }).createView();
  const stack = (texture) => texture.createView({ dimension: '2d-array' });
  const flat = (texture) => texture.createView({ dimension: '2d', baseArrayLayer: 0, arrayLayerCount: 1 });
  const lookGroup = bindGroup(device, lookLayout, [
    shadowMap,
    device.createSampler({ compare: 'greater', magFilter: 'linear', minFilter: 'linear' }),
    repeating,
    stack(textures.smallColours),
    stack(textures.smallSurfaces),
    flat(textures.hullColours),
    flat(textures.hullSurfaces),
    stack(textures.clothColours),
  ]);
  let now = 0;

  const timer = timed ? new GpuTimer(device) : null;
  controls.addEventListener('submit', (event) => event.preventDefault());
  controls.addEventListener('change', () => timer?.reset());
  const showSettings = () => {
    controls.speed.value = `${controls.wind.value} m/s`;
    controls.bearing.value = `${controls.direction.value}°`;
    controls.foreAngle.value = `${controls.fore.value}°`;
    controls.mainAngle.value = `${controls.main.value}°`;
    controls.share.value = `${controls.sails.value}%`;
    controls.rudderAngle.value = `${controls.rudder.value}°`;
  };
  controls.addEventListener('input', showSettings);

  // Moving the rudder control turns off automatic steering.
  controls.rudder.addEventListener('input', () => { controls.hold.checked = false; });
  showSettings();
  // Start further away in a narrow window, so that the whole ship fits.
  const look = { yaw: 2.35, pitch: 0.07, distance: limit((130 * canvas.clientHeight) / Math.max(canvas.clientWidth, 1), 98, 150) };
  orbit(canvas, look, { nearest: 16, furthest: 300, lowest: -0.17 });

  // Match the field order of `OceanScene` in `ocean_scene.wesl`.
  const scene = new ArrayBuffer(SCENE_BYTES);
  const floats = new Float32Array(scene);
  const integers = new Uint32Array(scene);
  const turn = (degrees) => (degrees * Math.PI) / 180;
  const wind = { speed: Number(controls.wind.value), direction: turn(Number(controls.direction.value)) };
  const cloudDrift = [0, 0];
  const gustDrift = [0, 0];
  let time = 0;

  // Change wind speed and direction gradually so the waves build smoothly. Return true if the
  // wind needed adjustment this frame.
  function moveWind(dt) {
    const speed = Number(controls.wind.value);
    let turning = turn(Number(controls.direction.value)) - wind.direction;
    turning -= 2 * Math.PI * Math.round(turning / (2 * Math.PI));
    const isChanging = speed !== wind.speed || turning !== 0;
    wind.speed += limit(speed - wind.speed, -4 * dt, 4 * dt);
    wind.direction += limit(turning, -0.5 * dt, 0.5 * dt);
    if (Math.abs(turning) < 1e-9) wind.direction = turn(Number(controls.direction.value));
    return isChanging;
  }

  function writeScene(dt, frame) {
    // The slider measures where wind comes from, clockwise from the initial heading (+z).
    // Convert to the direction it blows towards, with +x to the left of +z.
    const toward = [wind.speed * Math.sin(wind.direction), -wind.speed * Math.cos(wind.direction)];
    toward.forEach((speed, i) => {
      cloudDrift[i] += 0.0012 * speed * dt;
      gustDrift[i] = (((gustDrift[i] + speed * dt) % GUST_PERIOD) + GUST_PERIOD) % GUST_PERIOD;
    });
    const rise = (from, to) => {
      const t = limit((wind.speed - from) / (to - from), 0, 1);
      return t * t * (3 - 2 * t);
    };
    const storm = rise(8, 26);

    // The harder it blows, the shorter, steeper and higher the big waves get.
    const anger = rise(6, 35);
    floats.set([...toward, time, dt], 0);
    floats.set([look.yaw, look.pitch, look.distance, canvas.width / canvas.height], 4);
    floats.set([1.15 + 0.25 * storm, storm], 8);
    integers.set([1, frame], 10);
    floats.set([...cloudDrift, 0, turn(Number(controls.rudder.value))], 12);
    integers.set([Number(controls.hold.checked)], 16);
    floats.set([turn(Number(controls.fore.value)), turn(Number(controls.main.value)), Number(controls.sails.value) / 100, canvas.height], 17);
    floats.set([300000 * 0.25 ** anger, 1 + 1.1 * anger], 21);
    floats.set(gustDrift, 24);
    device.queue.writeBuffer(sceneBuffer, 0, scene);
  }

  // Draw everything on the ship except the ropes with the given pipelines.
  function drawShip(pass, meshes, sheets) {
    pass.setBindGroup(0, meshGroup);
    pass.setPipeline(meshes);
    pass.setVertexBuffer(0, vertexBuffer);
    pass.setIndexBuffer(indexBuffer, 'uint32');
    for (const [first, size, instance, copies] of ship.draws) pass.drawIndexed(size, copies, first, 0, instance);
    pass.setBindGroup(0, clothGroup);
    pass.setPipeline(sheets);
    pass.draw(SHEET_VERTICES, count('sheets'));
  }

  let frame = 0;
  controls.restart.addEventListener('click', () => {
    frame = 0;

    // Apply the selected wind immediately so a previous storm cannot damage the new ship.
    wind.speed = Number(controls.wind.value);
    wind.direction = turn(Number(controls.direction.value));
  });
  const fitCanvas = drawingTargets(device, canvas, linearFormat, SAMPLES);
  function drawFrame(dt) {
    now = 1 - now;
    const { colour, depth } = fitCanvas();
    if (frame === 0) resetShip();
    time = (time + dt) % REPEAT_TIME;
    const windChanges = moveWind(dt) || frame === 0;
    writeScene(dt, frame);

    const encoder = device.createCommandEncoder();
    const physics = encoder.beginComputePass({ timestampWrites: timer?.writes(0) });
    const run = (pipeline, bindings, ...workgroups) => {
      physics.setPipeline(pipeline);
      physics.setBindGroup(0, bindings);
      physics.dispatchWorkgroups(...workgroups);
    };
    sea.makeWaves(run, now, windChanges);
    run(sampleWater, waterGroups[now], Math.ceil(count('hull_parts') / 64));
    run(stepShip, shipGroup, 1);
    for (let i = 0; i < EXCHANGES; i++) {
      run(moveSheets, sheetsGroup, count('sheets'));
      run(pressSpars, pressGroup, SPARS + 1);
      run(moveRig, rigGroup, 1);
    }
    run(placeRopes, ropesGroup, Math.ceil(count('rope_points') / 64));
    run(placeCamera, cameraGroups[now], 1);
    run(stepFoam, foamGroups[now], ...sea.foamGroups);
    physics.end();

    // Draw the shadow map from the sun's viewpoint. Larger depth values are closer to the sun.
    const shade = encoder.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: { view: shadowMap, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' },
      timestampWrites: timer ? { querySet: timer.queries, beginningOfPassWriteIndex: 2 } : undefined,
    });
    drawShip(shade, meshShadow, clothShadow);
    shade.setBindGroup(0, linesGroup);
    shade.setPipeline(lineShadow);
    shade.draw(6, count('rope_segments'));
    shade.end();

    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: colour.createView(),
        resolveTarget: context.getCurrentTexture().createView({ format: linearFormat }),
        loadOp: 'clear',
        storeOp: 'discard',
      }],

      // Reversed depth runs from 1 at the near plane towards 0 at infinity.
      depthStencilAttachment: { view: depth.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' },
      timestampWrites: timer ? { querySet: timer.queries, endOfPassWriteIndex: 3 } : undefined,
    });
    pass.setBindGroup(0, seaGroups[now]);
    pass.setPipeline(sky);
    pass.draw(3);
    pass.setBindGroup(1, lookGroup);
    drawShip(pass, meshPipeline, clothPipeline);
    pass.setBindGroup(0, seaGroups[now]);
    pass.setPipeline(water);
    sea.drawWater(pass);

    // The thinnest ropes fade into whatever lies behind them, so draw them last.
    pass.setBindGroup(0, linesGroup);
    pass.setPipeline(linePipeline);
    pass.draw(6, count('rope_segments'));
    pass.end();
    timer?.resolve(encoder);
    shipLog.copy(encoder);
    device.queue.submit([encoder.finish()]);
    timer?.collect();
    shipLog.show();
    frame++;
  }
  runFrames({ canvas, device, isLost, timer, longestStep: MAX_FRAME_DT, draw: drawFrame });
}

main().catch(showFailure);
