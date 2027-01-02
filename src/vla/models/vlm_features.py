"""What our VLM understood from the images and the instruction, for the action expert.

The VLM is our own code (ViT, ModalityProjector, LanguageModel) with the published weights of SmolVLM2-500M, the VLM
used by SmolVLA. Like SmolVLA, we keep the first 16 layers of the language model. It is frozen: never trained here.

    [64 tokens, image 1][64 tokens, image 2][instruction]  →  16 layers  →  outputs [B, N, 960]
"""

import torch
import torch.nn as nn
from models.config import LMConfig, ProjectorConfig, ViTConfig, VLMConfig
from models.language_model import LanguageModel
from models.modality_projector import ModalityProjector
from models.vision_transformer import ViT

SMOLVLM2 = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"


def translate(name):
    """Name of a weight in our code → name of the same weight in SmolVLM2."""
    for a, b in (("vision.patch_embedding.conv.", "vision_model.embeddings.patch_embedding."),
                 ("vision.patch_embedding.position_embedding", "vision_model.embeddings.position_embedding.weight"),
                 ("vision.layer_norm.", "vision_model.post_layernorm."), ("vision.blocks.", "vision_model.encoder.layers."),
                 ("projector.proj.", "connector.modality_projection.proj."),
                 ("language.token_embedding.", "text_model.embed_tokens."), ("language.blocks.", "text_model.layers."),
                 ("language.norm.", "text_model.norm.")):
        if name.startswith(a):
            name = b + name[len(a):]
            break
    if name.startswith("vision_model."):
        return name.replace(".ln1.", ".layer_norm1.").replace(".ln2.", ".layer_norm2.").replace(".attn.", ".self_attn.")
    return (name.replace(".attn.out_proj.", ".self_attn.o_proj.").replace(".attn.", ".self_attn.")
            .replace(".norm1.", ".input_layernorm.").replace(".norm2.", ".post_attention_layernorm."))


class VLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.vision, self.projector, self.language = ViT(cfg.vit), ModalityProjector(cfg), LanguageModel(cfg.lm)

    def load_smolvlm2(self, weights):
        """Copy the SmolVLM2 weights. Stops if any of our weights is missing or has the wrong shape."""
        weights = {k.removeprefix("model."): v for k, v in weights.items()}
        ours = {k: v for k, v in self.named_parameters() if k != "language.head.weight"}  # head: not needed here
        with torch.no_grad():
            for name, p in ours.items():
                theirs = translate(name)
                if ".qkv_proj." in theirs:  # one matrix in our code, three in theirs
                    w = torch.cat([weights[theirs.replace("qkv_proj", f"{x}_proj")] for x in "qkv"])
                else:
                    w = weights[theirs]
                if name.endswith("position_embedding"):
                    w = w[None]
                if w.shape != p.shape:
                    raise ValueError(f"{name}: {tuple(p.shape)} in our code, {tuple(w.shape)} in SmolVLM2")
                p.copy_(w.to(p.dtype))
        return self

    @classmethod
    def from_smolvlm2(cls, device, n_layers=16):
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        cfg = VLMConfig(
            vit=ViTConfig(hidden_dim=768, inter_dim=3072, patch_size=16, img_size=512, n_heads=12, n_blocks=12, ln_eps=1e-6),
            lm=LMConfig(hidden_dim=960, inter_dim=2560, n_heads=15, n_kv_heads=5, n_blocks=n_layers, vocab_size=49280,
                        rms_eps=1e-5, re_base=100000, max_position_embeddings=8192, tie_weights=True),
            projector=ProjectorConfig(pixel_shuffle_factor=4, image_token_length=64))
        vlm = cls(cfg).load_smolvlm2(load_file(hf_hub_download(SMOLVLM2, "model.safetensors")))
        return vlm.to(device).eval().requires_grad_(False)

    def forward(self, images, tokens, mask):
        """images: list of [B, 3, 512, 512] in [-1, 1]; tokens and mask [B, L] → outputs [B, N, 960], mask [B, N]"""
        parts = [self.projector(self.vision(i)) for i in images] + [self.language.token_embedding(tokens)]
        embeds = torch.cat(parts, dim=1)
        image_mask = torch.ones(len(tokens), embeds.shape[1] - tokens.shape[1], dtype=torch.bool, device=tokens.device)
        mask = torch.cat((image_mask, mask.bool()), dim=1)
        outputs, _ = self.language(embeds, attention_mask=mask.long())
        return outputs, mask


@torch.no_grad()
def vlm_outputs(vlm, policy, batch):
    """SmolVLA only prepares the images and the tokens here; our VLM reads them."""
    images, _ = policy.prepare_images(batch)
    tokens, mask = batch["observation.language.tokens"], batch["observation.language.attention_mask"]
    with torch.autocast(tokens.device.type, dtype=torch.bfloat16):
        outputs, mask = vlm(images, tokens, mask)
    return outputs.float(), mask


def robot_state(batch):
    state = batch["observation.state"]
    return (state[:, -1] if state.ndim > 2 else state).float()
