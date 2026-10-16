# shared/

Host-independent code, used by the web extension.

- `shaders.wgsl` - the shader pipeline. Source of truth; never reference `srcTex` directly, use the prelude helpers.
- `prelude_web.wgsl` - extension host: source video is a `texture_external`.
- `prelude_texture.wgsl` - desktop host: source frame is a `texture_2d`.

The extension embeds `prelude_web.wgsl + shaders.wgsl` (in that order) into `dist/content.js` at build time:
`scripts/build-ext.mjs` exposes it to `src/content/gpu.ts` as the virtual module `virtual:wgsl`. There are no
generated copies to keep in sync; edit the files here and run

    npm run build        # rebuild dist/
    npm run check        # typecheck + tests + build (tests assert the embedded WGSL is byte-identical)
