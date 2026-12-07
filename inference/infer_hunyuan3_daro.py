import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM

# Load the base model (the local folder name should not contain dots)
model_id = "./HunyuanImage-3-Instruct-Distil"

kwargs = dict(
    attn_implementation="sdpa",
    trust_remote_code=True,
    torch_dtype="auto",
    device_map="auto",
    moe_impl="eager",  # Use "flashinfer" if FlashInfer is installed
    moe_drop_tokens=True,
)

model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
model.config.model_version = getattr(model.config, "model_version", None) or "HunyuanImage-3.0-Instruct"
model.load_tokenizer(model_id)

# Load and apply DaRo weights
daro_weights_path = hf_hub_download(
    repo_id="ZeyuJiang1/HunyuanImage-3.0-Instruct-Distil-DaRo",
    filename="daro_weights.safetensors",
)
# Or load from a local file:
# daro_weights_path = "./daro_weights.safetensors"

daro_weights = load_file(daro_weights_path)
params = dict(model.named_parameters())
with torch.no_grad():
    for name, tensor in daro_weights.items():
        params[name].copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))

# Text-to-Image generation
prompts = [
    "A cinematic 35mm photograph of a red fox sitting on a snowy pine branch at golden hour, crisp fur detail, shallow depth of field.",
    "A cozy sunlit Japanese cafe interior with wooden tables, pour-over coffee on a ceramic tray, warm natural light through large windows.",
    "An isometric miniature diorama of a futuristic coastal city with glowing glass towers and calm turquoise water, clean studio lighting.",
    "A portrait of an elderly craftsman in a workshop surrounded by wooden violins, dramatic window light, realistic skin texture.",
]

for idx, prompt in enumerate(prompts):
    _, samples = model.generate_image(
        prompt=prompt,
        seed=42 + idx,
        image_size="1024x1024",
        use_system_prompt="None",
        bot_task="image",
        diff_infer_steps=8,
        verbose=2,
    )
    samples[0].save(f"hunyuan3_daro_{idx:02d}.png")
