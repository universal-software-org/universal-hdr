// The GPU objects one overlay owns, against a fake device: everything created is freed by destroy(), also when a create fails halfway.
import { describe, expect, it } from 'vitest';
import { fakeDevice, fakeGpu } from './fakegpu';
import { FrameResources } from '../src/content/resources';

const FIXED = ['uhdr-uniforms', 'uhdr-hist', 'uhdr-stats', 'uhdr-dummy'];

describe('FrameResources', () => {
  it('creates the fixed buffers and textures, plus the probe buffer when asked', () => {
    const fd = fakeDevice();
    expect(new FrameResources(fakeGpu(fd)).probe).toBeNull();
    expect(fd.objects.map((o) => o.label)).toEqual(FIXED);
    const fd2 = fakeDevice();
    expect(new FrameResources(fakeGpu(fd2), true).probe).not.toBeNull();
    expect(fd2.objects.map((o) => o.label)).toEqual([...FIXED, 'uhdr-probe']);
  });

  it('frees what it created when a later create fails', () => {
    const fd = fakeDevice();
    fd.device.createTexture = () => {
      throw new Error('out of memory'); // the dummy texture, after the three buffers
    };
    expect(() => new FrameResources(fakeGpu(fd))).toThrow('out of memory');
    expect(fd.objects).toHaveLength(3);
    expect(fd.live()).toEqual([]);
  });

  it('makes the tone-map LUT on first use, unbuilt, and frees it with the frame-sized textures', () => {
    const fd = fakeDevice();
    const r = new FrameResources(fakeGpu(fd));
    const bg = r.toneLutBindGroup;
    expect(r.toneLutBindGroup).toBe(bg);
    expect(fd.live().map((o) => o.label)).toEqual([...FIXED, 'uhdr-tonelut']);
    r.toneLutKey = 'built';
    r.ensureMid(640, 360); // shares the LUT
    expect(fd.live().filter((o) => o.label === 'uhdr-tonelut')).toHaveLength(1);
    r.releaseFrameSized();
    expect(r.toneLutKey).toBe('');
    expect(fd.live().map((o) => o.label)).toEqual(FIXED);
    expect(r.toneLutBindGroup).not.toBe(bg);
  });

  it('keeps the mid target while the size stays and replaces it (freeing the old one) when it changes', () => {
    const fd = fakeDevice();
    const r = new FrameResources(fakeGpu(fd));
    const a = r.ensureMid(1920, 1080);
    expect(r.ensureMid(1920, 1080)).toBe(a);
    const b = r.ensureMid(1280, 720);
    expect(b).not.toBe(a);
    expect(a.texture).toMatchObject({ destroyed: true });
    expect(b.texture).toMatchObject({ destroyed: false, width: 1280, height: 720 });
  });

  it('frees a new mid texture whose bind groups could not be made', () => {
    const fd = fakeDevice();
    const r = new FrameResources(fakeGpu(fd));
    fd.failNext.bindGroup = new Error('bad layout');
    expect(() => r.ensureMid(640, 360)).toThrow('bad layout');
    expect(r.mid).toBeNull();
    expect(fd.live().map((o) => o.label)).toEqual(FIXED);
  });

  it('ensureClean tells when the clean textures are new, and releaseClean frees them', () => {
    const fd = fakeDevice();
    const r = new FrameResources(fakeGpu(fd));
    expect(r.ensureClean(320, 180)).toBe(true);
    r.cleanIdx = 1;
    expect(r.ensureClean(320, 180)).toBe(false);
    expect(r.cleanIdx).toBe(1);
    const first = r.clean!.textures;
    expect(r.ensureClean(640, 360)).toBe(true);
    expect(r.cleanIdx).toBe(0);
    expect(first.every((t) => (t as unknown as { destroyed: boolean }).destroyed)).toBe(true);
    r.releaseClean();
    expect(r.clean).toBeNull();
    expect(fd.live().map((o) => o.label)).toEqual(FIXED);
  });

  it('frees the first clean texture when the second cannot be made', () => {
    const fd = fakeDevice();
    const r = new FrameResources(fakeGpu(fd));
    const orig = fd.device.createTexture.bind(fd.device);
    let n = 0;
    fd.device.createTexture = ((d: GPUTextureDescriptor) => {
      if (n++ === 1) throw new Error('second');
      return orig(d);
    }) as GPUDevice['createTexture'];
    expect(() => r.ensureClean(320, 180)).toThrow('second');
    expect(r.clean).toBeNull();
    expect(fd.live().map((o) => o.label)).toEqual(FIXED);
  });

  it('releaseFrameSized frees the picture-sized textures and keeps the fixed ones; they are made again on demand', () => {
    const fd = fakeDevice();
    const r = new FrameResources(fakeGpu(fd));
    r.ensureMid(1920, 1080);
    r.ensureClean(640, 360);
    r.releaseFrameSized();
    expect(r.mid).toBeNull();
    expect(r.clean).toBeNull();
    expect(fd.live().map((o) => o.label)).toEqual(FIXED);
    expect(r.ensureMid(1920, 1080).texture).toMatchObject({ destroyed: false });
  });

  it('destroy frees everything, once, even when one object throws', () => {
    const fd = fakeDevice();
    const r = new FrameResources(fakeGpu(fd), true);
    r.ensureMid(640, 360);
    r.ensureClean(320, 180);
    fd.objects[0]!.destroy = () => {
      throw new Error('device lost');
    };
    r.destroy();
    r.destroy();
    expect(fd.live().map((o) => o.label)).toEqual(['uhdr-uniforms']); // the one that threw
    expect(r.mid).toBeNull();
    expect(r.clean).toBeNull();
    expect(r.destroyed).toBe(true);
  });
});
