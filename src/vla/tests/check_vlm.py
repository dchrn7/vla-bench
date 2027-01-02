"""Compare our VLM with the Hugging Face one, using the real SmolVLM2 weights (16 layers).

Usage: python tests/check_vlm.py            real weights
       python tests/check_vlm.py --tiny     tiny random model, nothing to download
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.config import LMConfig, ProjectorConfig, ViTConfig, VLMConfig  # noqa: E402
from models.vlm_features import SMOLVLM2, VLM  # noqa: E402
from transformers import AutoModel, SmolVLMConfig, SmolVLMModel  # noqa: E402

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
if "--tiny" in sys.argv:
    size, vocab = 64, 100
    ref = SmolVLMModel(SmolVLMConfig(
        vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, image_size=64, patch_size=8),
        text_config=dict(model_type="llama", hidden_size=60, intermediate_size=100, num_hidden_layers=3, num_attention_heads=15,
                         num_key_value_heads=5, vocab_size=vocab, rms_norm_eps=1e-5, max_position_embeddings=512, pad_token_id=0,
                         rope_parameters={"rope_type": "default", "rope_theta": 100000.0}),
        scale_factor=4, image_token_id=99, pad_token_id=0)).eval()
    ours = VLM(VLMConfig(
        vit=ViTConfig(hidden_dim=32, inter_dim=64, patch_size=8, img_size=64, n_heads=4, n_blocks=2, ln_eps=1e-6),
        lm=LMConfig(hidden_dim=60, inter_dim=100, n_heads=15, n_kv_heads=5, n_blocks=3, vocab_size=vocab, rms_eps=1e-5, re_base=100000,
                    max_position_embeddings=512, tie_weights=True),
        projector=ProjectorConfig(pixel_shuffle_factor=4, image_token_length=4))).eval().load_smolvlm2(ref.state_dict())
else:
    size, vocab = 512, 49000
    ref = AutoModel.from_pretrained(SMOLVLM2, dtype=torch.float32).eval()
    ref.text_model.layers = ref.text_model.layers[:16]
    ours = VLM.from_smolvlm2("cpu")
ref, ours = ref.to(device), ours.to(device)

images = [torch.rand(2, 3, size, size, device=device) * 2 - 1 for _ in range(2)]
tokens = torch.randint(5, vocab - 5, (2, 12), device=device)
mask = torch.ones_like(tokens)
mask[1, 8:] = 0


def compare(a, b, what):
    e = ((a - b).norm() / b.norm()).item()
    print(f"{what:<34} relative error {e:.1e}  {'OK' if e < 1e-3 else 'DIFFERENT'}")
    return e < 1e-3


with torch.no_grad():
    seen = ref.vision_model(pixel_values=images[0]).last_hidden_state
    good = compare(ours.vision(images[0]), seen, "1. image encoder")
    good &= compare(ours.projector(seen), ref.connector(seen), "2. projector")
    embeds = torch.cat([ref.connector(ref.vision_model(pixel_values=i).last_hidden_state) for i in images]
                       + [ref.text_model.get_input_embeddings()(tokens)], 1)
    full = torch.cat((torch.ones(2, embeds.shape[1] - 12, dtype=torch.long, device=device), mask), 1)
    theirs = ref.text_model(inputs_embeds=embeds, attention_mask=full).last_hidden_state
    outputs, m = ours(images, tokens, mask)
    good &= compare(outputs[m], theirs[m], "3. whole VLM")
    with torch.autocast(device, dtype=torch.bfloat16):
        fast, _ = ours(images, tokens, mask)
    print(f"   in fast bf16 mode: error {((fast[m].float() - theirs[m]).norm() / theirs[m].norm()).item():.1e} (small, not zero)")
print("OUR VLM = SmolVLM2" if good else "FAILED: our VLM differs from SmolVLM2")
sys.exit(not good)
