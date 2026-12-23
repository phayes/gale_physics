// Simulate waves and foam and draw the sea for both the ocean and ship demos.

import { loadShader } from './common.js';

// Match `ocean_scene.wesl`.
const POINTS = 256;
const TILES = 3;
const FOAM_CELLS = 512;
export const REPEAT_TIME = 1200;
export const SCENE_BYTES = 104;
export const VIEW_BYTES = 176;

// Match the rings of patches in `ocean_surface.wesl`. The outermost ring reaches 33 km.
const PATCH_CELLS = 8;
const RINGS = 12;
const PATCHES = RINGS * 16 * 16;

// Return triangle indices for a square patch whose vertices are stored row by row.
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

// Return a bind group. Give resources in order, or as `{ at, use }` to choose the binding.
export function bindGroup(device, layout, resources) {
  return device.createBindGroup({
    layout,
    entries: resources.map((resource, binding) => {
      const used = resource.use ?? resource;
      return { binding: resource.at ?? binding, resource: used instanceof GPUBuffer ? { buffer: used } : used };
    }),
  });
}

// Return a function that creates a compute pipeline for a shader entry point.
export function computeMaker(device) {
  return (module, entryPoint, layout = 'auto', constants = {}) => device.createComputePipelineAsync({
    label: entryPoint,
    layout,
    compute: { module, entryPoint, constants },
  });
}

// Keep two sets of wave displacements, foam textures and bind groups. Alternate `now` between
// 0 and 1 to write the current frame while reading the previous one.
export async function createSea(device, constants, sceneBuffer) {
  const compute = computeMaker(device);
  const [waves, shrink] = await Promise.all(['ocean_waves', 'ocean_shrink'].map((name) => loadShader(device, name)));

  // Wave setup and the row and column transforms share a layout and bind group.
  const wavesLayout = device.createBindGroupLayout({
    entries: [
      { buffer: { type: 'uniform' } },
      { buffer: { type: 'storage' } },
      { buffer: { type: 'storage' } },
      ...['rgba32float', 'rgba16float', 'rgba16float'].map((format) => (
        { storageTexture: { access: 'write-only', format, viewDimension: '2d-array' } }
      )),
    ].map((entry, binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, ...entry })),
  });
  const wavesPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [wavesLayout] });
  const [startWaves, addRows, addColumns, shrinkDisplacement, shrinkSurface] = await Promise.all([
    ...['start_waves', 'add_rows', 'add_columns'].map((name) => compute(waves, name, wavesPipelineLayout, constants.ocean_waves)),
    compute(shrink, 'shrink_displacement'),
    compute(shrink, 'shrink_surface'),
  ]);

  const storage = (label, size) => device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE });
  const starts = storage('starts', TILES * POINTS * POINTS * 16);
  const sums = storage('sums', TILES * POINTS * POINTS * 32);

  // Build smaller versions of each surface texture down to one pixel per tile.
  const levels = Math.log2(POINTS) + 1;
  const usage = GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING;
  const surfaceTexture = (label, format) => device.createTexture({ label, size: [POINTS, POINTS, TILES], format, mipLevelCount: levels, usage });
  const displacementTextures = [0, 1].map((i) => surfaceTexture(`displacement ${i}`, 'rgba32float'));
  const slopeTexture = surfaceTexture('slopes', 'rgba16float');
  const detailTexture = surfaceTexture('details', 'rgba16float');
  const oneLevel = (texture, baseMipLevel) => texture.createView({ dimension: '2d-array', baseMipLevel, mipLevelCount: 1 });
  const all = (texture) => texture.createView({ dimension: '2d-array' });
  const foam = [0, 1].map((i) => device.createTexture({
    label: `foam ${i}`, size: [FOAM_CELLS, FOAM_CELLS], format: 'rgba16float', usage,
  }).createView());
  const repeating = device.createSampler({
    addressModeU: 'repeat', addressModeV: 'repeat', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: 8,
  });

  const wavesGroups = displacementTextures.map((displacement) => bindGroup(device, wavesLayout, [
    sceneBuffer, starts, sums, oneLevel(displacement, 0), oneLevel(slopeTexture, 0), oneLevel(detailTexture, 0),
  ]));
  const shrinkGroups = displacementTextures.map((displacement) => {
    const steps = [];
    for (let level = 1; level < levels; level++) {
      const add = (pipeline, texture, at) => steps.push({
        pipeline,
        cells: POINTS >> level,
        group: bindGroup(device, pipeline.getBindGroupLayout(0), [oneLevel(texture, level - 1), { at, use: oneLevel(texture, level) }]),
      });
      add(shrinkDisplacement, displacement, 1);
      add(shrinkSurface, slopeTexture, 2);
      add(shrinkSurface, detailTexture, 2);
    }
    return steps;
  });

  const indices = patchIndices();
  const indexBuffer = device.createBuffer({ label: 'patch', size: indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(indexBuffer, 0, indices);

  // Vertex and fragment shaders share these bindings. The shader interpolates 32-bit
  // displacement samples itself. Append any extra bindings in `more`.
  const drawLayout = (more) => device.createBindGroupLayout({
    entries: [
      { buffer: { type: 'uniform' } },
      { buffer: { type: 'read-only-storage' } },
      { texture: { sampleType: 'unfilterable-float', viewDimension: '2d-array' } },
      { texture: { viewDimension: '2d-array' } },
      { texture: { viewDimension: '2d-array' } },
      { texture: {} },
      { sampler: {} },
      ...more,
    ].map((entry, binding) => ({ binding, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, ...entry })),
  });

  return {
    displacements: displacementTextures.map(all),
    slopes: all(slopeTexture),
    details: all(detailTexture),
    foam,
    repeating,
    drawLayout,

    // Update the waves for the current simulation time. Each call to `run` dispatches one
    // pipeline.
    makeWaves(run, now, windChanges) {
      if (windChanges) run(startWaves, wavesGroups[now], POINTS / 8, POINTS / 8, TILES);
      run(addRows, wavesGroups[now], POINTS, TILES);
      run(addColumns, wavesGroups[now], POINTS, TILES);
      for (const { pipeline, cells, group } of shrinkGroups[now]) {
        run(pipeline, group, Math.ceil(cells / 8), Math.ceil(cells / 8), TILES);
      }
    },
    foamGroups: [FOAM_CELLS / 8, FOAM_CELLS / 8],

    // Draw the water with the pipeline and bind group already set.
    drawWater(pass) {
      pass.setIndexBuffer(indexBuffer, 'uint16');
      pass.drawIndexed(indices.length, PATCHES);
    },
  };
}
