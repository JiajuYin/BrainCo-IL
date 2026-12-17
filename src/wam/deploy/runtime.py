"""Real Phoenix model runtime, imported only after a LOAD request."""
import copy
import os
from pathlib import Path
import numpy as np
from wam.brainco.artifacts import load_artifacts, inside
from wam.brainco.metadata import read_json, PROMPT, project, unproject, dimension_pad
from wam.brainco.data import normalize, unnormalize, resize_rgb
from .adapter import observation_state, observation_images, group_actions


class PhoenixPolicy:
    def __init__(self, checkpoint, *, device='cuda:0'):
        import torch
        from omegaconf import OmegaConf
        from hydra.utils import instantiate
        from wam.training.checkpoint import load_wam_checkpoint
        self.root = Path(checkpoint).resolve()
        self.config, self.contract = load_artifacts(self.root)
        self.interface = self.config['interface']
        self.device = device
        if not torch.cuda.is_available() and str(device).startswith('cuda'):
            raise RuntimeError('Real Phoenix LOAD requires an available CUDA device')
        model_cfg = copy.deepcopy(self.config['model'])
        model_cfg['action_dit_config']['embodiment_registry_path'] = str(inside(self.root, self.config['runtime']['registry']))
        codec = model_cfg['joint_visual_codec']
        codec['csvae_checkpoint_path'] = str(inside(self.root, codec['csvae_checkpoint_path']))
        codec['dino_kwargs']['checkpoint_path'] = str(inside(self.root, codec['dino_kwargs']['checkpoint_path']))
        os.environ['DIFFSYNTH_MODEL_BASE_PATH'] = str(inside(self.root, self.config['runtime']['common_root']))
        os.environ['DIFFSYNTH_SKIP_DOWNLOAD'] = '1'
        # Supported SDPA evaluator preserves the Joint96 attention mask.
        model_cfg['mot_attention_backend'] = 'sdpa'
        model_cfg['mot_flex_masked_batches'] = False
        model_cfg['mot_checkpoint_mixed_attn'] = False
        model_cfg['video_dit_config']['use_gradient_checkpointing'] = False
        model_cfg['action_dit_config']['use_gradient_checkpointing'] = False
        torch.manual_seed(int(self.config['runtime']['seed']))
        self.model = instantiate(OmegaConf.create(model_cfg), model_dtype=torch.bfloat16, device=device)
        load_wam_checkpoint(self.model, inside(self.root, self.config['runtime']['weights']))
        self.model.set_runtime_device(device)
        self.model.eval().requires_grad_(False)
        self.stats = read_json(inside(self.root, self.config['runtime']['statistics']))
        if self.stats['names'] != self.interface['names']:
            raise ValueError('Normalization names differ from model interface')
        manifest_path = inside(self.root, self.config['runtime']['text_manifest'])
        manifest = read_json(manifest_path)
        self.text = {}
        for entry in manifest['tasks'].values():
            row = torch.load(manifest_path.parent / entry['file'], map_location='cpu', weights_only=True)
            self.text[row['prompt']] = (row['context'], row['mask'])
        self.requests = 0

    def reset(self):
        self.requests = 0

    def infer(self, observation, *, rtc_prefix_condition=None):
        import torch
        from wam.inference.frame_joint import infer_frame_joint_window
        state = observation_state(observation, self.contract)
        images = observation_images(observation, self.contract)
        task = observation.get('task')
        if not isinstance(task, str):
            raise ValueError('Task text must be supplied')
        prompt = PROMPT.format(task=task)
        if prompt not in self.text:
            raise ValueError('Task text is not in this checkpoint text cache; prepare/export its real T5 embedding first')
        context, mask = self.text[prompt]
        pixels = torch.from_numpy(np.stack([resize_rgb(i) for i in images])).permute(0, 3, 1, 2).float()[None] / 127.5 - 1
        proprio = torch.from_numpy(project(normalize(state[None], self.stats, 'state'), self.interface))
        dims = torch.from_numpy(dimension_pad(self.interface)[None])
        with torch.inference_mode():
            result = infer_frame_joint_window(self.model, prompt=None, input_image=pixels,
                num_frames=9, action_horizon=32, proprio=proprio, context=context[None], context_mask=mask[None],
                camera_is_pad=torch.zeros((1, 3), dtype=torch.bool), action_dim_is_pad=dims,
                proprio_dim_is_pad=dims, embodiment_ids=torch.tensor([18], device=self.device),
                num_inference_steps=self.config['runtime']['num_inference_steps'],
                seed=self.config['runtime']['seed'] + self.requests,
                video_layout='latent_horizontal', video_view_names='main|left|right', decode_video=False,
                **({'rtc_prefix_condition': rtc_prefix_condition} if rtc_prefix_condition is not None else {}))
        self.requests += 1
        normalized = result['action'].detach().float().cpu().numpy()
        action = unnormalize(unproject(normalized, self.interface), self.stats).astype(np.float32)
        return group_actions(action, self.contract)
