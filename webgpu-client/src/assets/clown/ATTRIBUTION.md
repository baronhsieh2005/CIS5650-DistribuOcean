# Clown fish asset attribution

Based on [Fish](https://sketchfab.com/3d-models/fish-5a2b7976ef5c44658de22e98bf381277) by [rkuhlf](https://sketchfab.com/rkuhlf), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The original downloaded notice is preserved in `source-license.txt`. No endorsement by the original author is implied.

## Changes for DistribuOcean

- Selected the Clown fish model and its original opaque material parts.
- Baked the default node/skin pose, removed the pack placement, centered its posed bounds and applied a proper half-turn so the nose is +Z and dorsal is +Y. No animation clip was sampled.
- Uniformly normalized the model to 2.6 local units along Z. B2 applies the existing 0.25 geometry scale separately.
- Preserved the full reference geometry and its transformed normals, with original linear RGB material colors. The glTF default white factor is used only where the source omits that factor.
- Added exact position/color welding and offline RGB-aware medium/low simplification. Protected source faces retain model extents and representative disconnected fins/stripe components.
- Kept all levels in the same coordinate frame and compacted each into shared indexed geometry. Reduced index/vertex ordering is optimized for GPU rendering.
- Removed runtime skin, animation and UV data. Rendering uses opaque unlit base colors. Optimized normals retain a representative source normal for layout compatibility and are not equivalent for future lighting.

`clown-preparation.json` records source selection, transforms, colors, counts, simplification settings and data hashes.
