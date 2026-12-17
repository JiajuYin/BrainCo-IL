"""Frozen per-view Wan48/CSVAE48 bridge to the audited local encoder source."""
from __future__ import annotations
import weakref
from pathlib import Path
import torch
from torch import nn
from wam.utils.training_timing import timed, timing_count, timing_section, time_methods
from wam.optimizations import (
    batch_visual_enabled as _phoenix_batch_visual,
    compile_visual_mode as _phoenix_compile_visual,
    no_sync_enabled as _phoenix_no_sync,
    visual_channels_last_enabled as _phoenix_visual_cl3d,
)

def encoder_source_sha256(source_root: str | Path) -> str:
    """Compatibility API: runtime source hashing is disabled."""
    if str(source_root) != 'bundled://dino-csvae-v2':
        raise ValueError('Phoenix-MWA only supports its bundled DINO/CSVAE encoder')
    return None

def _load_csvae_encoder_class(source_root: str, expected_sha256: str):
    encoder_source_sha256(source_root)
    from .dino_csvae.online_dinov3_csvae_encoder import OnlineDinov3CSVAEEncoder
    return OnlineDinov3CSVAEEncoder

class JointVisualEncoder(nn.Module):
    """RGB [B,V,3,T,256,256] -> [B,96,1+(T-1)/4,16,V*16].

    The WAM owns the VAE. A weak reference avoids duplicating its checkpoint
    keys, while the frozen CSVAE/DINO branch is registered here.
    """

    def __init__(self, vae: nn.Module, csvae_encoder: nn.Module, *, allow_cpu_for_tests=False, current_conditioning='legacy_clip_prefix'):
        super().__init__()
        if csvae_encoder is None:
            raise ValueError('A csvae_encoder is required')
        self._vae_ref = weakref.ref(vae)
        self.csvae_encoder = csvae_encoder
        self.allow_cpu_for_tests = bool(allow_cpu_for_tests)
        if current_conditioning not in ('legacy_clip_prefix', 'independent_single_frame_v1'):
            raise ValueError(f'Unknown current_conditioning: {current_conditioning}')
        self.current_conditioning = current_conditioning
        self.metadata = {'channel_order': ['wan_vae48', 'csvae48'], 'camera_order': ['main', 'left', 'right'], 'posterior': 'mean', 'per_camera_input_hw': [256, 256], 'temporal_compression': 4, 'extra_latent_scaling': 'none', 'csvae': getattr(csvae_encoder, 'metadata', {})}
        if current_conditioning != 'legacy_clip_prefix':
            self.metadata['current_conditioning'] = current_conditioning
        self.requires_grad_(False)
        vae.requires_grad_(False)
        self.train(False)

    @classmethod
    def from_config(cls, config: dict, *, vae: nn.Module, device):
        config = dict(config)
        source_root = str(config['source_root'])
        source_digest = None
        encoder_class = _load_csvae_encoder_class(source_root, source_digest)
        dino_kwargs = dict(config['dino_kwargs'])
        from .dino_csvae.provenance import RUNTIME
        dino_kwargs['starvla_source_path'] = str(RUNTIME)
        dino_kwargs['dinov3_source_path'] = str(RUNTIME / 'dinov3')
        csvae = encoder_class(dino_kwargs=dino_kwargs, csvae_checkpoint_path=str(config['csvae_checkpoint_path']), expected_csvae_step=None).to(device=device)
        wrapper = cls(vae, csvae, current_conditioning=config.get('current_conditioning', 'legacy_clip_prefix'))
        wrapper.metadata.update(source_root=source_root, source_sha256=source_digest)
        return wrapper

    def train(self, mode=True):
        super().train(False)
        vae = self._vae_ref()
        if vae is not None:
            vae.eval()
        return self

    def _encode_wan_batched(self, vae: nn.Module, rgb_bcthw: torch.Tensor) -> torch.Tensor:
        model = vae.model
        if _phoenix_visual_cl3d() and not getattr(self, "_wan_cl3d_ready", False):
            for _m in (*model.encoder.modules(), model.conv1):
                if isinstance(_m, nn.Conv3d) and _m.weight.ndim == 5:
                    _m.weight.data = _m.weight.data.to(memory_format=torch.channels_last_3d)
            self._wan_cl3d_ready = True
        if _phoenix_visual_cl3d():
            rgb_bcthw = rgb_bcthw.to(memory_format=torch.channels_last_3d)
        compile_mode = _phoenix_compile_visual()
        if compile_mode != "off" and hasattr(torch, "compile") and rgb_bcthw.device.type == "cuda":
            fn = getattr(self, "_compiled_wan_encode", None)
            if fn is None:
                from wam.model.backbones.wan22.wan_video_vae import patchify as _wan_patchify, count_conv3d as _count_conv3d
                n_cache = _count_conv3d(model.encoder)

                def _stateless_wan_encode(x: torch.Tensor) -> torch.Tensor:
                    x = _wan_patchify(x, patch_size=2)
                    t = x.shape[2]
                    iter_ = 1 + (t - 1) // 4
                    feat_map = [None] * n_cache
                    out = None
                    for i in range(iter_):
                        feat_idx = [0]
                        if i == 0:
                            out, feat_map, feat_idx = model.encoder(
                                x[:, :, :1, :, :], feat_cache=feat_map, feat_idx=feat_idx
                            )
                        else:
                            out_, feat_map, feat_idx = model.encoder(
                                x[:, :, 1 + 4 * (i - 1):1 + 4 * i, :, :], feat_cache=feat_map, feat_idx=feat_idx
                            )
                            out = torch.cat([out, out_], dim=2)
                    mu, _ = model.conv1(out).chunk(2, dim=1)
                    sc = vae.scale
                    if isinstance(sc[0], torch.Tensor):
                        s0 = sc[0].to(dtype=mu.dtype, device=mu.device).view(1, model.z_dim, 1, 1, 1)
                        s1 = sc[1].to(dtype=mu.dtype, device=mu.device).view(1, model.z_dim, 1, 1, 1)
                        mu = (mu - s0) * s1
                    else:
                        sc_t = sc.to(dtype=mu.dtype, device=mu.device)
                        mu = (mu - sc_t[0]) * sc_t[1]
                    return mu

                compile_kwargs = {"backend": "inductor", "dynamic": False, "fullgraph": False}
                if compile_mode == "reduce-overhead":
                    compile_kwargs["mode"] = "reduce-overhead"
                fn = torch.compile(_stateless_wan_encode, **compile_kwargs)
                self._compiled_wan_encode = fn
            with timing_section("wan_vae"):
                z = fn(rgb_bcthw)
            if compile_mode == "reduce-overhead":
                z = z.clone()
            return z
        model.clear_cache()
        try:
            with timing_section("wan_vae"):
                z = model.encode(rgb_bcthw, vae.scale)
        finally:
            model.clear_cache()
        return z

    @torch.no_grad()
    @timed('joint_encoder')
    def encode(self, video: torch.Tensor, *, camera_is_pad: torch.Tensor | None):
        if video.ndim != 6 or video.shape[1:3] != (3, 3) or video.shape[-2:] != (256, 256):
            raise ValueError('Joint96 requires RGB [B,3,3,T,256,256]')
        batch, views, _, frames, _, _ = video.shape
        if frames < 1 or (frames - 1) % 4:
            raise ValueError('Joint96 requires T=1+4k')
        if camera_is_pad is None or camera_is_pad.dtype != torch.bool or tuple(camera_is_pad.shape) != (batch, views):
            raise ValueError('Joint96 requires bool camera_is_pad[B,3]')
        pad = camera_is_pad.to(device=video.device)
        if pad.all(dim=1).any():
            raise ValueError('Every sample must contain a real camera')
        vae = self._vae_ref()
        if vae is None:
            raise RuntimeError('Owning WAM VAE no longer exists')
        device = next(vae.parameters()).device
        if device.type != 'cuda' and (not self.allow_cpu_for_tests):
            raise ValueError('Real joint96 encoding requires CUDA; use injected doubles for CPU tests')
        rgb = video.masked_fill(pad[:, :, None, None, None, None], -1.0)
        if not rgb.is_floating_point():
            raise ValueError('Real RGB must be finite floating values in [-1,1]')
        if not _phoenix_no_sync() and (not torch.isfinite(rgb).all() or rgb.min() < -1.001 or (rgb.max() > 1.001)):
            raise ValueError('Real RGB must be finite floating values in [-1,1]')
        rgb = rgb.to(device=device, dtype=torch.bfloat16)
        pad = pad.to(device=device)
        self.train(False)
        latent_t = (frames - 1) // 4 + 1
        with torch.autocast(device_type=device.type, enabled=False):
            if _phoenix_batch_visual() and hasattr(vae, 'model') and hasattr(vae, 'scale'):
                rgb_flat = rgb.reshape(batch * views, 3, frames, 256, 256)
                pad_flat = pad.reshape(batch * views)
                has_pad = bool(pad_flat.any().item()) if not _phoenix_no_sync() else False
                if not has_pad:
                    z_all = self._encode_wan_batched(vae, rgb_flat.contiguous())
                    if tuple(z_all.shape) != (batch * views, 48, latent_t, 16, 16) or (not _phoenix_no_sync() and not torch.isfinite(z_all).all()):
                        raise ValueError('Invalid batched Wan48 output')
                else:
                    valid_idx = (~pad_flat).nonzero(as_tuple=False).squeeze(-1)
                    z_valid = self._encode_wan_batched(vae, rgb_flat.index_select(0, valid_idx).contiguous())
                    z_all = rgb.new_zeros((batch * views, 48, latent_t, 16, 16))
                    z_all.index_copy_(0, valid_idx, z_valid.to(dtype=z_all.dtype))
                wan = z_all.reshape(batch, views, 48, latent_t, 16, 16).permute(0, 2, 3, 4, 1, 5).reshape(batch, 48, latent_t, 16, views * 16)
            else:
                samples = []
                for b in range(batch):
                    encoded_views = []
                    for v in range(views):
                        if pad[b, v]:
                            z = rgb.new_zeros((1, 48, latent_t, 16, 16))
                        else:
                            vae.model.clear_cache()
                            try:
                                with timing_section('wan_vae'):
                                    z = vae.encode([rgb[b, v].contiguous()], device=device, tiled=False)
                                timing_count('wan_vae_real_views')
                            finally:
                                vae.model.clear_cache()
                            if tuple(z.shape) != (1, 48, latent_t, 16, 16) or (not _phoenix_no_sync() and not torch.isfinite(z).all()):
                                raise ValueError('Invalid per-view Wan48 output')
                        encoded_views.append(z)
                    samples.append(torch.cat(encoded_views, dim=-1))
                wan = torch.cat(samples, dim=0)
        transport = rgb.permute(0, 2, 3, 4, 1, 5).reshape(batch, 3, frames, 256, views * 256)
        with timing_section('dino_csvae'), time_methods([(getattr(self.csvae_encoder, 'dino', None), 'encode_raw_video_latents', 'dino'), (getattr(self.csvae_encoder, 'csvae', None), 'encode_mean', 'csvae')]):
            transport = transport.contiguous()
            if self.current_conditioning == 'independent_single_frame_v1':
                current = torch.cat([self.csvae_encoder.encode_raw_video_latents(transport[b:b + 1, :, :1].contiguous(), num_views=views) for b in range(batch)], dim=0)
                if frames == 1:
                    csvae = current
                else:
                    full = self.csvae_encoder.encode_raw_video_latents(transport, num_views=views)
                    csvae = torch.cat((current, full[:, :, 1:]), dim=2)
            else:
                csvae = self.csvae_encoder.encode_raw_video_latents(transport, num_views=views)
        if csvae.shape != wan.shape or (not _phoenix_no_sync() and not torch.isfinite(csvae).all()):
            raise ValueError(f'Wan/CSVAE geometry or finiteness mismatch: {wan.shape}, {csvae.shape}')
        valid_width = (~pad).repeat_interleave(16, dim=1)[:, None, None, None, :]
        return torch.cat((wan, csvae.to(wan)), dim=1).masked_fill(~valid_width, 0).contiguous()

    @torch.no_grad()
    def decode_rgb(self, latents: torch.Tensor):
        if latents.ndim != 5 or latents.shape[1] != 96 or latents.shape[-2:] != (16, 48):
            raise ValueError('Joint96 RGB decode expects three 16x16 camera slots')
        vae = self._vae_ref()
        if vae is None:
            raise RuntimeError('Owning WAM VAE no longer exists')
        device = next(vae.parameters()).device
        views = []
        for view in range(3):
            z = latents[:, :48, :, :, 16 * view:16 * (view + 1)].contiguous()
            vae.model.clear_cache()
            try:
                views.append(vae.decode(z, device=device, tiled=False))
            finally:
                vae.model.clear_cache()
        return torch.cat(views, dim=-1)
