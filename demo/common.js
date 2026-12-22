// Each demo page needs elements with IDs `message` and `loading`.
// Run `cargo run --example link_demo` to build the shaders in `generated/`.

export const message = document.querySelector('#message');
export const loading = document.querySelector('#loading');

// The demo shaders use this WGSL feature to pass pointers to shared workgroup memory.
export const SCRATCH_FEATURE = 'unrestricted_pointer_parameters';

export function fail(text) {
  message.textContent = text;
  throw new Error(text);
}

// Return the device, whether it supports timing and a check for device loss. Check
// `isLost()` before drawing each frame. Device errors appear on the page.
export async function openDevice() {
  if (!navigator.gpu) fail('This browser has no WebGPU.');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) fail('WebGPU found no graphics adapter.');
  const timed = adapter.features.has('timestamp-query');
  const device = await adapter.requestDevice({ requiredFeatures: timed ? ['timestamp-query'] : [] });
  let lost = false;
  device.lost.then((info) => {
    lost = true;
    loading.remove();
    message.textContent = `The graphics device was lost. Reload the page to restart. ${info.message}`;
  });
  device.addEventListener('uncapturederror', (event) => {
    message.textContent = event.error.message;
    console.error(event.error.message);
  });
  return { device, timed, isLost: () => lost };
}

export async function loadShader(device, name) {
  const response = await fetch(`generated/${name}.wgsl`);
  if (!response.ok) fail(`generated/${name}.wgsl is missing. Run: cargo run --example link_demo`);
  const module = device.createShaderModule({ label: name, code: await response.text() });
  const errors = (await module.getCompilationInfo()).messages.filter((m) => m.type === 'error');
  if (errors.length) fail(`${name}.wgsl:${errors[0].lineNum}: ${errors[0].message}`);
  return module;
}

// Load the workgroup size and shared memory size for each effect that needs them.
export async function loadConstants() {
  const response = await fetch('generated/constants.json');
  if (!response.ok) fail('generated/constants.json is missing. Run: cargo run --example link_demo');
  return response.json();
}

// Time physics and drawing separately. Read timestamps without holding up the next
// frame. Results may arrive a few frames later.
export class GpuTimer {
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
