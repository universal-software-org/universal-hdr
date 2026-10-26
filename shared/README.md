# shared/

Host-independent code, used by the web extension.

- `shaders.wgsl` - the shader pipeline. Source of truth; never reference `srcTex` directly, use the prelude helpers.
- `prelude_web.wgsl` - extension host: source video is a `texture_external`.
- `prelude_texture.wgsl` - desktop host: source frame is a `texture_2d`.

The extension embeds `prelude_web.wgsl + shaders.wgsl` (in that order) into the background worker at build time:
the Vite plugin in `scripts/assets.mjs` exposes it as the virtual module `virtual:wgsl`, and the worker sends it to each frame's content
script the first time that frame sets up the GPU (`src/content/assets.ts`). There are no
generated copies to keep in sync; edit the files here and run

    npm run build        # rebuild .output/chrome-mv3/
    npm run check        # typecheck + tests + build (tests assert the embedded WGSL is byte-identical)
