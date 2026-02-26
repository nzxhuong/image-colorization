"""
Generate colorized images from grayscale inputs using FlowMatchingDiffusion.
"""

import argparse
import os
import clip
import numpy as np
import torch as th
from PIL import Image
from guided_diffusion.gaussian_diffusion import OTColor

from guided_diffusion.script_util import (
    model_and_diffusion_defaults,
    create_model_and_diffusion,
    add_dict_to_argparser,
    args_to_dict,
)


def main():
    args = create_argparser().parse_args()

    device = th.device("cuda" if th.cuda.is_available() else "cpu")

    print("creating model and diffusion...")
    model, base_diffusion = create_model_and_diffusion(
        **args_to_dict(args, model_and_diffusion_defaults().keys())
    )
    model.load_state_dict(th.load(args.model_path, map_location="cpu", weights_only=True))
    model.to(device)
    if args.use_fp16:
        model.convert_to_fp16()
    model.eval()

    print("loading CLIP model...")
    clip_model, _ = clip.load("ViT-B/32", device=device)
    prompt = "red fish"
    negative_prompt = "a grayscale image with no color"
    
    color = OTColor(
        #use_timesteps=space_timesteps(1000, [1000]),
        betas=base_diffusion.betas,
        model_mean_type=base_diffusion.model_mean_type,
        model_var_type=base_diffusion.model_var_type,
        loss_type=base_diffusion.loss_type,
        rescale_timesteps=base_diffusion.rescale_timesteps,
    )

    print("loading grayscale image...")
    # Load RGB image
    image = Image.open(args.input_path).convert('RGB')  # Ensure it's RGB
    image = image.resize((args.image_size, args.image_size))
    
    # Convert to tensor: [B, 3, H, W]
    rgb_array = np.array(image)  # (H, W, 3)
    
    y = th.tensor(rgb_array).float().to(device)
    y = y.permute(2, 0, 1).unsqueeze(0)  # [B, 3, H, W]
    y = (y / 127.5) - 1.0  # Normalize to [-1, 1]

    print("colorizing...")
    # Initialize x with same shape as y
    #x = th.randn_like(y)
    # print(device)
    # Run colorization
    with th.no_grad():
        colorized, gray_im = color.sample(
            model=model,
            x=y, 
            num_steps=args.num_steps,
            t0=args.t0,
            clip_model=clip_model,
            prompt=prompt,
            negative_prompt=negative_prompt,
            clip_scale=args.clip_scale,
        )

    # Convert back to image: [-1, 1] -> [0, 255]
    colorized = ((colorized + 1) * 127.5).clamp(0, 255).to(th.uint8)
    colorized = colorized.squeeze(0).permute(1, 2, 0).cpu().numpy()
    
    # Convert gray_im to PIL Image as well
    if isinstance(gray_im, th.Tensor):
        gray_im = ((gray_im + 1) * 127.5).clamp(0, 255).to(th.uint8)
        gray_im = gray_im.squeeze().cpu().numpy()  # [1, 1, H, W] -> [H, W]
        gray_im = Image.fromarray(gray_im, mode='L')  # Grayscale mode

    # Save result
    output_path = args.output_path or f"colorized_{os.path.basename(args.input_path)}"
    Image.fromarray(colorized).save(output_path)
    print(f"saved colorized image to {output_path}")
    
    # Optionally create comparison image with original RGB
    if args.rgb_reference_path:
        print("creating comparison image...")
        #rgb_ref = Image.open(args.rgb_reference_path).convert('RGB')
        #rgb_ref = rgb_ref.resize((args.image_size, args.image_size))
        
        # Create side-by-side comparison: grayscale | colorized | original
        comparison = Image.new('RGB', (args.image_size * 2, args.image_size))
        #gray_rgb = Image.fromarray(rgb_array)
        comparison.paste(gray_im, (0, 0))
        comparison.paste(Image.fromarray(colorized), (args.image_size, 0))
        #comparison.paste(rgb_ref, (args.image_size * 2, 0))
        
        comp_path = output_path.replace('.png', '_comparison.png').replace('.jpg', '_comparison.png')
        comparison.save(comp_path)
        print(f"saved comparison to {comp_path}")


def create_argparser():
    defaults = dict(
        input_path="",
        rgb_reference_path= True,  # Optional: original RGB image for comparison
        output_path="",
        model_path="",
        use_clip=True,
        clip_scale=100.0,
        num_steps=100,
        t0=0.2,
    )
    defaults.update(model_and_diffusion_defaults())
    parser = argparse.ArgumentParser()
    add_dict_to_argparser(parser, defaults)
    return parser


if __name__ == "__main__":
    main()
