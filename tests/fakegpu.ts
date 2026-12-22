// A fake WebGPU device for the overlay and resource tests: it records what is created and destroyed and which passes are encoded, so the
// tests can check lifetimes and pass order without a GPU. The real WGSL and real pixels are covered by the e2e tests (e2e/).
import { vi } from 'vitest';
import type { GpuState } from '../src/content/gpu';

vi.stubGlobal('GPUBufferUsage', {
  MAP_READ: 1,
  COPY_SRC: 4,
  COPY_DST: 8,
  UNIFORM: 64,
  STORAGE: 128,
  QUERY_RESOLVE: 512,
});
vi.stubGlobal('GPUTextureUsage', {
  COPY_SRC: 1,
  COPY_DST: 2,
  TEXTURE_BINDING: 4,
  STORAGE_BINDING: 8,
  RENDER_ATTACHMENT: 16,
});
vi.stubGlobal('GPUMapMode', { READ: 1 });
vi.stubGlobal('GPUShaderStage', { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 });

export interface FakeObject {
  label: string;
  kind: 'buffer' | 'texture';
  destroyed: boolean;
  width: number;
  height: number;
  /** Textures only. */
  format?: string;
  usage?: number;
  destroy: () => void;
  createView: () => { of: FakeObject };
}

/** One dispatch of a compute pass, with what was set for it. */
export interface Dispatch {
  pipeline?: unknown;
  /** Label of the texture and of the buffer bound at each binding. */
  textures: Record<number, string>;
  buffers: Record<number, string>;
  /** dispatchWorkgroups' counts. */
  counts: number[];
}

export interface EncodedPass {
  kind: 'render' | 'compute';
  label?: string;
  /** Label of the first color attachment's texture ('canvas' for the canvas texture). */
  target?: string;
  pipeline?: unknown;
  draws: number;
  dispatches: number;
  /** The workgroup counts of the last dispatch. */
  dispatched?: number[];
  /** Labels of all the color attachments. */
  attachments: string[];
  /** Label of the texture bound at each texture binding (from createBindGroup's entries). */
  bound: Record<number, string>;
  /** Every dispatch of a compute pass, in order (`dispatches` counts them). */
  calls: Dispatch[];
  /** The pass's `timestampWrites`, as the timer handed them out. */
  timestamps?: unknown;
}

export interface FakeDevice {
  device: GPUDevice;
  objects: FakeObject[];
  /** Passes of every submitted command buffer, in order; `frames` splits them per submit. */
  frames: EncodedPass[][];
  writes: { buffer: unknown; data: ArrayBufferView }[];
  /** importExternalTexture calls; set `importError` to make the next ones throw. */
  imports: number;
  importError: Error | null;
  /** While set, submitted work stays unfinished (onSubmittedWorkDone pends); `finishWork` completes all of it. */
  holdWork: boolean;
  finishWork: () => void;
  /** Makes `device.lost` resolve. */
  lose: (message?: string) => void;
  /** Makes every pipeline whose shader module's source this answers for fail with the answer, as a compiler rejecting it would. */
  refuse: ((code: string, entryPoint: string) => string | undefined) | null;
  /** Makes the next create* of this kind throw. */
  failNext: Partial<Record<'buffer' | 'texture' | 'bindGroup' | 'pipeline', Error>>;
  live: () => FakeObject[];
  /** Pipelines created, by label, with the entry points they use, their bind-group layout entries and color targets. */
  pipelines: {
    label: string;
    entryPoints: string[];
    entries: GPUBindGroupLayoutEntry[];
    targets: number;
    formats: string[];
    /** The source of the shader module. */
    code?: string;
  }[];
  /** Fires the device's uncapturederror listeners. */
  uncaptured: (message: string) => void;
  /** What getCompilationInfo reports for the next shader modules. */
  compileMessages: { type: string; message: string; lineNum: number; linePos: number }[];
}

/** A shader module's entry point exists in its source (the fake device compiles nothing, so this is what it checks). */
const hasEntryPoint = (code: string, name: string): boolean => new RegExp(`\\bfn\\s+${name}\\s*\\(`).test(code);

export function fakeDevice(): FakeDevice {
  let lose!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((r) => (lose = r));
  const held: (() => void)[] = [];
  // oxlint-disable-next-line unicorn/no-thenable -- a promise-like that calls back at once
  const syncDone = { then: (done: () => void) => (done(), undefined) };
  const fd: FakeDevice = {
    device: null as unknown as GPUDevice,
    objects: [],
    frames: [],
    writes: [],
    imports: 0,
    importError: null,
    holdWork: false,
    finishWork: () => held.splice(0).forEach((resolve) => resolve()),
    lose: (message = 'lost') => lose({ reason: 'unknown', message } as GPUDeviceLostInfo),
    refuse: null,
    failNext: {},
    live: () => fd.objects.filter((o) => !o.destroyed),
    pipelines: [],
    compileMessages: [],
    uncaptured: (message) => {
      for (const l of errorListeners) l({ error: { message } });
    },
  };
  const errorListeners: ((ev: { error: { message: string } }) => void)[] = [];
  /** Checks the stages' entry points against the module source, like a real device would, and records the pipeline. */
  const pipeline = async (d: {
    label?: string;
    vertex?: GPUProgrammableStage;
    fragment?: GPUProgrammableStage;
    compute?: GPUProgrammableStage;
    layout?: { layouts: { entries: GPUBindGroupLayoutEntry[] }[] };
  }) => {
    const err = fd.failNext.pipeline;
    if (err) {
      delete fd.failNext.pipeline;
      throw err;
    }
    const stages = [d.vertex, d.fragment, d.compute].filter((st): st is GPUProgrammableStage => !!st);
    for (const st of stages) {
      const code = (st.module as unknown as { code?: string }).code;
      if (code !== undefined && !hasEntryPoint(code, st.entryPoint ?? ''))
        throw new Error(`${d.label}: no entry point ${st.entryPoint}`);
      const why = code === undefined ? undefined : fd.refuse?.(code, st.entryPoint ?? '');
      if (why) throw new Error(why);
    }
    fd.pipelines.push({
      label: d.label ?? '',
      entryPoints: stages.map((st) => st.entryPoint ?? ''),
      entries: (d.layout?.layouts ?? []).flatMap((l) => [...l.entries]),
      targets: [...((d.fragment as GPUFragmentState | undefined)?.targets ?? [])].length,
      formats: [...((d.fragment as GPUFragmentState | undefined)?.targets ?? [])].map((t) => t!.format),
      code: (stages.at(-1)?.module as unknown as { code?: string } | undefined)?.code,
    });
    return { name: d.label };
  };
  const make = (
    kind: 'buffer' | 'texture',
    desc: { label?: string; size?: unknown; format?: string; usage?: number },
  ): FakeObject => {
    const err = fd.failNext[kind];
    if (err) {
      delete fd.failNext[kind];
      throw err;
    }
    const size = Array.isArray(desc.size) ? (desc.size as number[]) : [Number(desc.size) || 0, 1];
    const o: FakeObject = {
      label: desc.label ?? '',
      kind,
      destroyed: false,
      width: size[0] ?? 0,
      height: size[1] ?? 1,
      format: desc.format,
      usage: desc.usage,
      destroy: () => {
        o.destroyed = true;
      },
      createView: () => ({ of: o }),
    };
    fd.objects.push(o);
    return o;
  };
  const passOf = (
    kind: EncodedPass['kind'],
    desc: { label?: string; colorAttachments?: { view: unknown }[]; timestampWrites?: unknown },
  ) => {
    const view = desc.colorAttachments?.[0]?.view as { of?: FakeObject } | undefined;
    const p: EncodedPass = {
      kind,
      label: desc.label,
      target: view?.of?.label,
      draws: 0,
      dispatches: 0,
      attachments: (desc.colorAttachments ?? []).map((c) => (c.view as { of?: FakeObject }).of?.label ?? ''),
      bound: {},
      calls: [],
      timestamps: desc.timestampWrites,
    };
    let group: { textures?: Record<number, string>; buffers?: Record<number, string> } = {};
    return {
      record: p,
      api: {
        setPipeline: (pl: unknown) => {
          p.pipeline = pl;
        },
        setBindGroup: (_: number, g: typeof group) => {
          group = g;
          Object.assign(p.bound, g.textures);
        },
        draw: () => {
          p.draws++;
        },
        dispatchWorkgroups: (...counts: number[]) => {
          p.dispatched = counts;
          p.dispatches++;
          p.calls.push({
            pipeline: p.pipeline,
            textures: { ...group.textures },
            buffers: { ...group.buffers },
            counts,
          });
        },
        end: () => {},
      },
    };
  };
  const device = {
    lost,
    limits: { maxTextureDimension2D: 8192, maxComputeWorkgroupsPerDimension: 65535 },
    addEventListener: (type: string, l: (ev: { error: { message: string } }) => void) => {
      if (type === 'uncapturederror') errorListeners.push(l);
    },
    createShaderModule: (d: GPUShaderModuleDescriptor) => ({
      code: d.code,
      getCompilationInfo: () => Promise.resolve({ messages: fd.compileMessages }),
    }),
    createBindGroupLayout: (d: GPUBindGroupLayoutDescriptor) => ({ label: d.label, entries: d.entries }),
    createPipelineLayout: (d: GPUPipelineLayoutDescriptor) => ({ layouts: d.bindGroupLayouts }),
    createSampler: () => ({ sampler: true }),
    createQuerySet: () => ({ querySet: true }),
    createRenderPipelineAsync: pipeline,
    createComputePipelineAsync: pipeline,
    createBuffer: (d: GPUBufferDescriptor) => make('buffer', d),
    createTexture: (d: GPUTextureDescriptor) => make('texture', d),
    createBindGroup: (d: GPUBindGroupDescriptor) => {
      const err = fd.failNext.bindGroup;
      if (err) {
        delete fd.failNext.bindGroup;
        throw err;
      }
      // A real device wants exactly the layout's bindings. (The named stand-in layouts of fakeGpu have none to check.)
      const entries = [...d.entries];
      const wanted = (d.layout as { entries?: GPUBindGroupLayoutEntry[] }).entries;
      if (wanted) {
        const list = (of: { binding: number }[]) =>
          of
            .map((e) => e.binding)
            .sort((a, b) => a - b)
            .join();
        if (list(entries) !== list([...wanted]))
          throw new Error(`${d.label}: bindings ${list(entries)}, the layout has ${list([...wanted])}`);
      }
      const textures: Record<number, string> = {};
      const buffers: Record<number, string> = {};
      for (const e of entries) {
        const { of, buffer } = e.resource as { of?: FakeObject; buffer?: FakeObject };
        if (of) textures[e.binding] = of.label;
        if (buffer?.label !== undefined) buffers[e.binding] = buffer.label;
      }
      return { label: d.label, textures, buffers };
    },
    importExternalTexture: () => {
      fd.imports++;
      if (fd.importError) throw fd.importError;
      return { external: true };
    },
    createCommandEncoder: () => {
      const passes: EncodedPass[] = [];
      return {
        beginRenderPass: (d: GPURenderPassDescriptor) => {
          const { record, api } = passOf('render', d as never);
          passes.push(record);
          return api;
        },
        beginComputePass: (d: GPUComputePassDescriptor = {}) => {
          const { record, api } = passOf('compute', d as never);
          passes.push(record);
          return api;
        },
        copyTextureToBuffer: () => {},
        finish: () => passes,
      };
    },
    destroy: vi.fn(),
    queue: {
      writeBuffer: (buffer: unknown, _offset: number, data: ArrayBufferView) => fd.writes.push({ buffer, data }),
      submit: (cmds: EncodedPass[][]) => {
        for (const c of cmds) fd.frames.push(c);
      },
      // Finished work is reported at once (a thenable that calls back synchronously), so tests that draw frame after frame are never throttled.
      onSubmittedWorkDone: () => (fd.holdWork ? new Promise<void>((resolve) => held.push(resolve)) : syncDone),
    },
  };
  fd.device = device as unknown as GPUDevice;
  return fd;
}

/** A GpuState around a fake device: named stand-ins for the layouts and pipelines, no AI pipelines yet. */
export function fakeGpu(fd: FakeDevice = fakeDevice(), canvasFormat: GPUTextureFormat = 'rgba16float'): GpuState {
  const named = (name: string) => ({ name }) as never;
  return {
    adapter: named('adapter'),
    device: fd.device,
    timer: null,
    hasF16: false,
    hasSubgroupSize32: false,
    hasFormatsTier1: false,
    module: named('module'),
    canvasFormat,
    ai: new Map(),
    micro: new Map(),
    builds: new Map(),
    buildFailures: new Map(),
    layoutEasu: named('layoutEasu'),
    layoutFinal: named('layoutFinal'),
    layoutFinalDirect: named('layoutFinalDirect'),
    layoutCompute: named('layoutCompute'),
    layoutStats: named('layoutStats'),
    layoutToneLut: named('layoutToneLut'),
    sampler: named('sampler'),
    easuPipeline: named('easu'),
    thumbPipeline: named('thumb'),
    finalPipeline: named('final'),
    finalDirectPipeline: named('finalDirect'),
    histPipeline: named('hist'),
    statsPipeline: named('stats'),
    toneLutPipeline: named('toneLut'),
  };
}

/** The name of the pipeline a recorded pass used. */
export const pipelineName = (p: EncodedPass): string => (p.pipeline as { name?: string } | undefined)?.name ?? '?';
