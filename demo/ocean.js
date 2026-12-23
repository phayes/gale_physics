// Run the ocean demo in WebGPU. Generate the WGSL files in `demo/generated/` with
// `cargo run --example link_demo` before serving the page.

import {
  GpuTimer, SCRATCH_FEATURE, drawingTargets, fail, limit, loadConstants, loadShader, openDevice, orbit, runFrames, showFailure,
} from './common.js';
import { REPEAT_TIME, SCENE_BYTES, VIEW_BYTES, bindGroup, computeMaker, createSea } from './sea.js';

const canvas = document.querySelector('#view');
const controls = document.querySelector('#controls');

// Match `ocean_hull.wesl` and `ocean_objects.wesl`. The boat consists of 5 sheets and 9 boxes.
const BARRELS = 7;
const OBJECT_BYTES = 64;
const BOAT_INSTANCES = 14;
const SHEET_VERTICES = 48 * 16 * 6;

const SAMPLES = 4;
const MAX_FRAME_DT = 1 / 30;
const WIND_DIRECTION = [0.80, 0.60];

async function main() {
  if (navigator.gpu && !navigator.gpu.wgslLanguageFeatures?.has(SCRATCH_FEATURE)) {
    fail(`The ocean needs a browser with the WGSL feature ${SCRATCH_FEATURE}.`);
  }
  const { device, timed, isLost } = await openDevice();
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const linearFormat = `${format}-srgb`;
  context.configure({ device, format, viewFormats: [linearFormat], alphaMode: 'opaque' });

  const names = ['ocean_float', 'ocean_camera', 'ocean_foam', 'ocean_draw', 'ocean_objects'];
  const [constants, float, camera, foam, draw, objects] = await Promise.all([
    loadConstants(),
    ...names.map((name) => loadShader(device, name)),
  ]);
  const buffer = (label, size, usage) => device.createBuffer({ label, size, usage });
  const sceneBuffer = buffer('scene', SCENE_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
  const viewBuffer = buffer('view', VIEW_BYTES, GPUBufferUsage.STORAGE);
  const objectBuffer = buffer('objects', (1 + BARRELS) * OBJECT_BYTES, GPUBufferUsage.STORAGE);
  const sea = await createSea(device, constants, sceneBuffer);

  const both = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;
  const drawLayout = sea.drawLayout([{ buffer: { type: 'read-only-storage' } }]);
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
  const compute = computeMaker(device);
  const render = (module, layout, vertex, fragment, depthCompare, depthWriteEnabled) => device.createRenderPipelineAsync({
    label: vertex,
    layout: pipelineLayout(layout),
    vertex: { module, entryPoint: vertex },
    fragment: { module, entryPoint: fragment, targets: [{ format: linearFormat }] },
    depthStencil: { format: 'depth32float', depthCompare, depthWriteEnabled },
    multisample: { count: SAMPLES },
  });
  const [stepBoat, stepBarrels, placeCamera, stepFoam, sky, water, boat, barrels] = await Promise.all([
    compute(float, 'step_boat', pipelineLayout(floatLayout)),
    compute(float, 'step_barrels', pipelineLayout(floatLayout)),
    compute(camera, 'place_camera'),
    compute(foam, 'step_foam'),
    render(draw, drawLayout, 'sky_vertex', 'paint_sky', 'always', false),
    render(draw, drawLayout, 'water_vertex', 'paint_water', 'greater', true),
    render(objects, objectsLayout, 'boat_vertex', 'paint_object', 'greater', true),
    render(objects, objectsLayout, 'barrel_vertex', 'paint_object', 'greater', true),
  ]);

  // Use `now` to select this frame's textures and keep the previous waves and foam available.
  const group = (layout, resources) => bindGroup(device, layout, resources);
  const { displacements, slopes, details, repeating } = sea;
  const floatGroups = [0, 1].map((now) => group(floatLayout, [
    sceneBuffer, objectBuffer, displacements[1 - now], displacements[now],
  ]));
  const cameraGroups = displacements.map((displacement) => group(placeCamera.getBindGroupLayout(0), [
    sceneBuffer, viewBuffer, displacement, objectBuffer,
  ]));
  const foamGroups = [0, 1].map((now) => group(stepFoam.getBindGroupLayout(0), [
    sceneBuffer, viewBuffer, slopes, details, repeating, sea.foam[1 - now], sea.foam[now],
  ]));
  const drawGroups = [0, 1].map((now) => group(drawLayout, [
    sceneBuffer, viewBuffer, displacements[now], slopes, details, sea.foam[now], repeating, objectBuffer,
  ]));
  const objectsGroup = group(objectsLayout, [sceneBuffer, viewBuffer, objectBuffer]);
  let now = 0;

  const timer = timed ? new GpuTimer(device) : null;
  controls.addEventListener('submit', (event) => event.preventDefault());
  controls.addEventListener('change', () => timer?.reset());
  const showSpeed = () => { controls.speed.value = `${controls.wind.value} m/s`; };
  controls.wind.addEventListener('input', showSpeed);
  showSpeed();
  const look = { yaw: 0.45, pitch: 0.2, distance: 14 };
  orbit(canvas, look, { nearest: 6, furthest: 120, lowest: 0.02 });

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
    floats.set([300000, 1], 21);
    device.queue.writeBuffer(sceneBuffer, 0, scene);
  }

  // Frame 0 puts everything back to its start.
  let frame = 0;
  controls.restart.addEventListener('click', () => { frame = 0; });
  const fitCanvas = drawingTargets(device, canvas, linearFormat, SAMPLES);
  function drawFrame(dt) {
    now = 1 - now;
    const { colour, depth } = fitCanvas();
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
    sea.makeWaves(run, now, windChanges);
    run(stepBoat, floatGroups[now], 1);
    run(stepBarrels, floatGroups[now], 1);
    run(placeCamera, cameraGroups[now], 1);
    run(stepFoam, foamGroups[now], ...sea.foamGroups);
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
    sea.drawWater(pass);
    pass.end();
    timer?.resolve(encoder);
    device.queue.submit([encoder.finish()]);
    timer?.collect();
    frame++;
  }
  runFrames({ canvas, device, isLost, timer, longestStep: MAX_FRAME_DT, draw: drawFrame });
}

main().catch(showFailure);
