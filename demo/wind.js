// Fill the wind texture that the garden's effects read. Used by the demo and the benchmark.

// Match `wind_side` in `breeze.wesl`.
const WIND_SIDE = 64;

// Record and submit the pass that fills the texture. `module` is the `bake_wind` shader.
// Return the bind group entries for `breeze.wesl`.
export async function bakeWind(device, module) {
  const texture = device.createTexture({
    label: 'wind',
    size: [WIND_SIDE, WIND_SIDE, WIND_SIDE],
    dimension: '3d',
    format: 'rgba16float',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  });
  const pipeline = await device.createComputePipelineAsync({ label: 'bake_wind', layout: 'auto', compute: { module, entryPoint: 'bake_wind' } });
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: texture.createView() }],
  }));
  const groups = WIND_SIDE / 4;
  pass.dispatchWorkgroups(groups, groups, groups);
  pass.end();
  device.queue.submit([encoder.finish()]);

  // The pattern repeats, so blend across opposite faces of the texture.
  const sampler = device.createSampler({
    addressModeU: 'repeat', addressModeV: 'repeat', addressModeW: 'repeat', magFilter: 'linear', minFilter: 'linear',
  });
  return [{ binding: 19, resource: texture.createView() }, { binding: 20, resource: sampler }];
}
