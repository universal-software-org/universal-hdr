// Fake WebGPU device for overlay, gpu, shader-layout, and resources tests.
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
  format?: string;
  usage?: number;
  destroy: () => void;
  createView: () => { of: FakeObject };
}

export interface EncodedPass {
  kind: 'render' | 'compute';
  pipeline?: unknown;
  target?: string;
  bound: Record<number, string>;
  calls: { textures: Record<number, string> }[];
}

export interface FakeDevice {
  device: GPUDevice;
  objects: FakeObject[];
  frames: EncodedPass[][];
  writes: { buffer: unknown; data: ArrayBufferView }[];
  imports: number;
  importError: Error | null;
  holdWork: boolean;
  finishWork: () => void;
  lose: (message?: string) => void;
  refuse: ((code: string, entryPoint: string) => string | undefined) | null;
  failNext: Partial<Record<'buffer' | 'texture' | 'bindGroup' | 'pipeline', Error>>;
  live: () => FakeObject[];
  pipelines: {
    label: string;
    entryPoints: string[];
    entries: GPUBindGroupLayoutEntry[];
    targets: number;
    formats: string[];
    code?: string;
  }[];
}

const hasEntryPoint = (code: string, name: string): boolean => new RegExp(`\\bfn\\s+${name}\\s*\\(`).test(code);

export function fakeDevice(): FakeDevice {
  let lose!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((r) => (lose = r));
  const held: (() => void)[] = [];
  // oxlint-disable-next-line unicorn/no-thenable
  const syncDone = { then: (done: () => void) => (done(), undefined) };
  const fd: FakeDevice = {
    device: null as unknown as GPUDevice,
    objects: [],
    frames: [],
    writes: [],
    imports: 0,
    importError: null,
    holdWork: false,
    finishWork: () => held.splice(0).forEach((r) => r()),
    lose: (message = 'lost') => lose({ reason: 'unknown', message } as GPUDeviceLostInfo),
    refuse: null,
    failNext: {},
    live: () => fd.objects.filter((o) => !o.destroyed),
    pipelines: [],
  };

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

  const passOf = (kind: EncodedPass['kind'], desc?: { colorAttachments?: { view: unknown }[] }) => {
    const view = desc?.colorAttachments?.[0]?.view as { of?: FakeObject } | undefined;
    const record: EncodedPass = { kind, target: view?.of?.label, bound: {}, calls: [] };
    let group: { textures?: Record<number, string> } = {};
    return {
      record,
      api: {
        setPipeline: (pl: unknown) => (record.pipeline = pl),
        setBindGroup: (_: number, g: typeof group) => {
          group = g;
          Object.assign(record.bound, g.textures);
        },
        draw: () => {},
        dispatchWorkgroups: () => record.calls.push({ textures: { ...group.textures } }),
        end: () => {},
      },
    };
  };

  fd.device = {
    lost,
    limits: { maxTextureDimension2D: 8192, maxComputeWorkgroupsPerDimension: 65535 },
    addEventListener: () => {},
    createShaderModule: (d: GPUShaderModuleDescriptor) => ({
      code: d.code,
      getCompilationInfo: () => Promise.resolve({ messages: [] }),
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
      for (const e of entries) {
        const { of } = e.resource as { of?: FakeObject };
        if (of) textures[e.binding] = of.label;
      }
      return { label: d.label, textures };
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
        beginComputePass: () => {
          const { record, api } = passOf('compute');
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
      onSubmittedWorkDone: () => (fd.holdWork ? new Promise<void>((r) => held.push(r)) : syncDone),
    },
  } as unknown as GPUDevice;
  return fd;
}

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

export const pipelineName = (p: EncodedPass): string => (p.pipeline as { name?: string } | undefined)?.name ?? '?';
