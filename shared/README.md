# shared/

Host-independent code, used by the web extension.

- `shaders.wgsl` - the shader pipeline. Source of truth; never reference `srcTex` directly, use the prelude helpers.
- `prelude_web.wgsl` - extension host: source video is a `texture_external`.
- `prelude_texture.wgsl` - desktop host: source frame is a `texture_2d`.

The extension's `shaders.wgsl` and the `WGSL` block in `content.js` are generated:

    node scripts/build.mjs          # regenerate
    node scripts/build.mjs --check  # exit 1 if stale (use in CI / before committing)
