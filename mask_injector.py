import torch
import torch.nn.functional as F


class SelfLiftH3SAM3MaskInjector:
    """
    Converts a normal ComfyUI MASK (for example from SAM3/MFM)
    into the noise_mask expected by the H3 AV latent used by SelfLift.

    Input:
      latent: H3 LATENT containing nested video+audio samples
      mask: standard ComfyUI MASK, typically [B,H,W], [T,H,W] or [B,T,H,W]

    Output:
      latent with:
        - original nested H3 samples preserved
        - noise_mask added as a regular tensor [B,1,T,H,W]
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "mask": ("MASK",),
            },
            "optional": {
                "threshold": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                    },
                ),
                "invert_mask": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("LATENT", "MASK")
    RETURN_NAMES = ("latent", "mask")
    FUNCTION = "inject"
    CATEGORY = "MiniMax H3/SAM3"

    @staticmethod
    def _get_video_shape(samples):
        if not getattr(samples, "is_nested", False):
            raise ValueError(
                "Expected H3 nested video+audio samples. "
                "The latent must come from the H3 AV pipeline."
            )

        streams = list(samples.unbind())
        if len(streams) != 2:
            raise ValueError(
                f"Expected 2 nested streams (video+audio), got {len(streams)}."
            )

        video = streams[0]
        audio = streams[1]

        if not isinstance(video, torch.Tensor) or not isinstance(audio, torch.Tensor):
            raise ValueError("H3 nested streams are not regular tensors.")

        if video.ndim != 5:
            raise ValueError(
                f"Expected video stream BCTHW (5D), got {tuple(video.shape)}."
            )

        if audio.ndim != 4:
            raise ValueError(
                f"Expected audio stream BCST (4D), got {tuple(audio.shape)}."
            )

        return tuple(video.shape)

    @staticmethod
    def _normalize_mask(mask, batch, target_t, target_h, target_w):
        if not isinstance(mask, torch.Tensor):
            raise ValueError("MASK input is not a torch.Tensor.")

        if mask.numel() == 0:
            raise ValueError("MASK input is empty.")

        # Convert to float and remove accidental singleton/channel dimensions.
        m = mask.float()

        # Standard ComfyUI MASK is normally [B,H,W].
        # Video masks commonly arrive as [T,H,W] or [B,T,H,W].
        if m.ndim == 2:
            # Single static mask -> one frame, one batch.
            m = m.unsqueeze(0).unsqueeze(0)  # B,T,H,W
        elif m.ndim == 3:
            # Ambiguous 3D mask: treat first dimension as time unless it
            # already equals the latent batch size and is a single-frame mask.
            if m.shape[0] == batch and batch > 1:
                m = m.unsqueeze(1)  # B,1,H,W
            else:
                m = m.unsqueeze(0)  # B=1,T,H,W
        elif m.ndim == 4:
            # Assume B,T,H,W.
            pass
        elif m.ndim == 5:
            # Accept B,1,T,H,W and squeeze the channel dimension.
            if m.shape[1] != 1:
                raise ValueError(
                    f"5D MASK must be B,1,T,H,W; got {tuple(m.shape)}."
                )
            m = m[:, 0]
        else:
            raise ValueError(
                f"Unsupported MASK shape {tuple(mask.shape)}. "
                "Expected [H,W], [T,H,W], [B,H,W], [B,T,H,W] or [B,1,T,H,W]."
            )

        if m.shape[0] not in (1, batch):
            raise ValueError(
                f"Mask batch {m.shape[0]} is incompatible with latent batch {batch}."
            )

        if m.shape[0] == 1 and batch > 1:
            m = m.expand(batch, -1, -1, -1)

        # B,T,H,W -> B,1,T,H,W
        m = m.unsqueeze(1)

        # Interpolate in one operation so that a frame-level SAM mask can
        # be converted to the latent temporal resolution as well as spatial
        # resolution.
        m = F.interpolate(
            m,
            size=(target_t, target_h, target_w),
            mode="trilinear",
            align_corners=False,
        )

        return m.clamp(0.0, 1.0).contiguous()

    def inject(self, latent, mask, threshold=0.0, invert_mask=False):
        if not isinstance(latent, dict) or "samples" not in latent:
            raise ValueError("Expected a ComfyUI LATENT dictionary with 'samples'.")

        result = latent.copy()
        samples = result["samples"]

        batch, _channels, target_t, target_h, target_w = self._get_video_shape(samples)

        m = self._normalize_mask(
            mask=mask,
            batch=batch,
            target_t=target_t,
            target_h=target_h,
            target_w=target_w,
        )

        if invert_mask:
            m = 1.0 - m

        # Optional hard threshold. threshold=0 keeps the original soft mask.
        if threshold > 0.0:
            m = (m >= threshold).to(dtype=torch.float32)

        if not torch.isfinite(m).all().item():
            raise ValueError("Generated noise_mask contains NaN/Inf values.")

        # This is the critical integration point:
        # SelfLiftH3SAM3MaskAdapter reads result["noise_mask"].
        result["noise_mask"] = m

        print(
            "[SelfLiftH3SAM3MaskInjector] "
            f"SAM mask {tuple(mask.shape)} -> "
            f"H3 noise_mask {tuple(m.shape)}"
        )

        return (result, m)


NODE_CLASS_MAPPINGS = {
    "SelfLiftH3SAM3MaskInjector": SelfLiftH3SAM3MaskInjector,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SelfLiftH3SAM3MaskInjector": "SelfLift H3 - SAM3 Mask Injector",
}
