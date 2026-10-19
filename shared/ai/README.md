# AI upscaler weights

The luma doublers the AI upscaler runs, listed in `models.json` (id, name, blob, shape, and the preset -> model map). Names are the
architecture, `C<ReLU layers>F<channels>`; `R-` means the net adds its output to a bicubic 2x of the luma; Medium and High use a layout with ReLU after every layer but the last and no long skip ("all ReLU"); Max keeps ArtCNN's own layout. `scripts/ai_ref.py` is the numpy forward
pass, `scripts/gen-ai-wgsl.py` generates the shader passes, and `golden.json` holds reference output pixels per model (`ai_ref.py --write-golden`).

| Preset | Model | Blob | Layers | Params | Passes |
|---|---|---|---|---|---|
| Low | none (plain EASU) | | | | |
| Medium | R-C1F8 | `c1f8.bin` | 1->8, 2 x 8->8 (all ReLU), 8->4, bicubic base, no skip | 1,540 | 4 |
| High | R-C2F12 | `c2f12.bin` | 1->12, 3 x 12->12 (all ReLU), 12->4, bicubic base, no skip | about 4,400 | 5 |
| Max | ArtCNN DS | `artcnn-ds.bin` | 1->16, 4 x 16->16 + ReLU, 16->16, 16->4 | 12,340 | 7 |

Blob layout (vec4 units, g = channels / 4): L0 `10g`, then `mid + 1` hidden layers of `36g^2 + g`, then the last layer `36g + 1`; see the docstring of
`scripts/gen-ai-wgsl.py`.

## Licence

- `artcnn-ds.bin` is ArtCNN C4F16 DS (Artoriuz/ArtCNN, MIT, see `LICENSE-ArtCNN`), converted from the author's `ArtCNN_C4F16_DS.onnx` into this blob layout (same function) by
  `scripts/onnx-to-blob.py`, which reproduces the committed file byte for byte.
- `c1f8.bin` and `c2f12.bin` are part of this project and are released under the repository's MPL 2.0 licence (`../../LICENSE`).
