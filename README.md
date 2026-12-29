# SelfLift H3 - SAM3 Mask Injector

Custom ComfyUI node that connects a standard ComfyUI `MASK` (for example
from SAM3/MFM) to an H3 `LATENT` and creates the `noise_mask` consumed by
`SelfLift H3 - SAM3 Mask Adapter`.

## Install

Copy this folder into:

ComfyUI/custom_nodes/SelfLift-H3-SAM3-Mask-Injector/

Then restart ComfyUI.

## Intended graph

SAM3 / MFM MASK
      |
      v
SelfLift H3 - SAM3 Mask Injector
      |
      v
SelfLift H3 - SAM3 Mask Adapter
      |
      v
SelfLiftH3Sampler

The Injector accepts the normal ComfyUI MASK and resizes it to the temporal
and spatial dimensions of the H3 video latent.

## Important

The input LATENT must be the H3 AV latent that contains the nested video+audio
samples. The node does not replace or modify the nested audio sample.

The output `mask` is also exposed for preview/debugging.
