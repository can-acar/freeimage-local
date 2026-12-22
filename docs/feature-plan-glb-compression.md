# Feature plan: compressed ship GLBs for the game

Status: planned, not started. Start after the glass canopy and ESRGAN work is merged.

## Why

Measured on the colony ship `20261205-015358-5550123.glb`:

| | Size |
|---|---|
| fi-serve GLB | 10.9 MB: textures 10.3 MB (5 × PNG), geometry 0.69 MB |
| OGame export (WebP textures) | 1.6 MB |

WebP only shrinks the download. On the GPU, every texture is decoded back to raw RGBA. One ship with five 2048² textures uses about 80+ MB of VRAM with mipmaps. Each extra ship type in a battle adds that again.

## Goal

- Texture VRAM per ship down to about 1/4–1/6 with KTX2 (Basis Universal).
- Geometry from about 0.69 MB to about 0.1–0.2 MB with `KHR_mesh_quantization` + `EXT_meshopt_compression`.
- No visible quality loss in the game.

## Scope

1. **Export step.** Add one `gltfpack` pass at the end of `export_to_ogame` in `ui/serve.py`, after `add_engine_anchors`.
   - Keep the named nodes `hull`, `spin`, `glass` and `engine_*`. Without that, ring spin, the glass shell and the flame anchors break.
   - Albedo, metallic-roughness and emissive: ETC1S. Normal map: UASTC, since ETC1S breaks normals.
   - Glass RGBA texture: check that the alpha survives.
   - If `gltfpack` is missing, fall back to the current WebP export.
2. **Game side** (`/Users/r00t/Projects/ogame`): register `MeshoptDecoder` and `KTX2Loader` (with the Basis transcoder) on the GLTFLoader. The folder is not in git, so back it up before editing.
3. **Tool.** Install `gltfpack` as a single binary, a download of a few MB. Pin its version in `install.sh` or `requirements-3d.txt`.

## Acceptance

- Test: the export round trip keeps the `spin`, `glass` and `engine_*` nodes, the glass `BLEND` alpha, and the engine anchor positions, within the tolerance of the quantization.
- Measurement: file size and texture VRAM before and after, for the colony ship and the cruiser.
- Visual: a side-by-side render of the hull, the normal-map detail and the glass, in the game.
- An `omer` review, because this changes the wire format.

## Out of scope

Quantizing the ML models (Hunyuan3D, Z-Image). That affects generation speed and memory, not the in-game render, and is a separate topic.
