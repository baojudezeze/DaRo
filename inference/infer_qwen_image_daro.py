import math
import torch
from diffusers import DiffusionPipeline, FlowMatchEulerDiscreteScheduler, QwenImageTransformer2DModel

if torch.cuda.is_available():
    torch_dtype = torch.bfloat16
    device = "cuda"
else:
    torch_dtype = torch.float32
    device = "cpu"

# Load DaRo fine-tuned transformer directly (avoids downloading the 40GB base transformer)
transformer = QwenImageTransformer2DModel.from_pretrained(
    "ZeyuJiang1/Qwen-Image-DaRo",
    torch_dtype=torch_dtype,
)

# 8-step Euler scheduler (shift = 3, shift_terminal = None)
scheduler = FlowMatchEulerDiscreteScheduler(
    base_image_seq_len=256,
    base_shift=math.log(3),
    invert_sigmas=False,
    max_image_seq_len=8192,
    max_shift=math.log(3),
    num_train_timesteps=1000,
    shift=1.0,
    shift_terminal=None,
    stochastic_sampling=False,
    time_shift_type="exponential",
    use_beta_sigmas=False,
    use_dynamic_shifting=True,
    use_exponential_sigmas=False,
    use_karras_sigmas=False,
)

# Load text encoder, tokenizer, and VAE from official Qwen/Qwen-Image
pipe = DiffusionPipeline.from_pretrained(
    "Qwen/Qwen-Image",
    transformer=transformer,
    scheduler=scheduler,
    torch_dtype=torch_dtype,
).to(device)

prompts = [
    "A cinematic 35mm photograph of a red fox sitting on a snowy pine branch at golden hour, crisp fur detail, shallow depth of field.",
    "A cozy sunlit Japanese cafe interior with wooden tables, pour-over coffee on a ceramic tray, warm natural light through large windows.",
    "An isometric miniature diorama of a futuristic coastal city with glowing glass towers and calm turquoise water, clean studio lighting.",
    "A portrait of an elderly craftsman in a workshop surrounded by wooden violins, dramatic window light, realistic skin texture.",
]

aspect_ratios = {
    "1:1": (1328, 1328),
    "16:9": (1664, 928),
    "9:16": (928, 1664),
    "4:3": (1472, 1104),
    "3:4": (1104, 1472),
    "3:2": (1584, 1056),
    "2:3": (1056, 1584),
}

width, height = aspect_ratios["1:1"]

for idx, prompt in enumerate(prompts):
    image = pipe(
        prompt=prompt,
        width=width,
        height=height,
        num_inference_steps=8,
        true_cfg_scale=1.0,
        generator=torch.Generator(device=device).manual_seed(42 + idx),
    ).images[0]
    image.save(f"qwen_image_daro_{idx:02d}.png")
