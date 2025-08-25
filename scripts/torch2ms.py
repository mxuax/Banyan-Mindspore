# convert_ckpt.py
# Automated migration utility for converting PyTorch checkpoints to MindSpore format.
# This script is designed for the Banyan model architecture.

import torch
import mindspore as ms
from mindspore import Tensor, Parameter
import argparse
import os

def convert_pytorch_to_mindspore(pth_file_path: str, ckpt_file_path: str):
    """
    Loads weights from a PyTorch .pth file, converts them, and saves them
    as a MindSpore .ckpt file.

    Args:
        pth_file_path (str): Path to the source PyTorch .pth checkpoint file.
        ckpt_file_path (str): Path to the destination MindSpore .ckpt file.
    """
    print(f"Protocol initiated: Converting {os.path.basename(pth_file_path)} to {os.path.basename(ckpt_file_path)}.")

    # 1. Load PyTorch checkpoint onto CPU
    print(f"Loading PyTorch weights from: {pth_file_path}")
    try:
        # The provided Banyan checkpoint has an extra 'model' key
        checkpoint = torch.load(pth_file_path, map_location=torch.device('cpu'))['model']
    except Exception as e:
        print(f"Warning: Failed to load checkpoint with 'model' key, trying without it. Error: {e}")
        try:
            checkpoint = torch.load(pth_file_path, map_location=torch.device('cpu'))
        except Exception as load_err:
            print(f"[CRITICAL] Failed to load PyTorch checkpoint. Error: {load_err}")
            return

    # 2. Define the parameter name mapping from PyTorch to MindSpore
    # This map is critical for aligning the different naming conventions.
    param_map = {
        'embedding.weight': 'embedding.embedding_table',
        'comp_fn.comp_l': 'comp_fn.comp_l',
        'comp_fn.comp_r': 'comp_fn.comp_r',
        'comp_fn.cb': 'comp_fn.cb',
        'out.weight': 'out.weight',
        'out.bias': 'out.bias',
    }
    print("Parameter translation map defined.")

    # 3. Iterate, convert, and collect parameters for MindSpore
    # The ms.save_checkpoint function requires a list of dictionaries.
    ms_params_list = []
    converted_count = 0
    for name_pt, param_pt in checkpoint.items():
        if name_pt in param_map:
            name_ms = param_map[name_pt]
            param_np = param_pt.detach().cpu().numpy()
            param_ms_tensor = Tensor(param_np)

            ms_params_list.append({'name': name_ms, 'data': param_ms_tensor})
            converted_count += 1
            print(f"  - Converted: {name_pt} -> {name_ms} (shape: {param_ms_tensor.shape})")
        else:
            # This warning is expected for decomp_fn parameters, which are not used in the MindSpore model.
            print(f"Warning: Parameter '{name_pt}' not found in mapping and will be skipped.")

    if not ms_params_list:
        print("[CRITICAL] No parameters were converted. Check the parameter map and the input checkpoint file.")
        return

    print(f"Total parameters converted: {converted_count}")

    # 4. Save the collected parameters to a MindSpore checkpoint file
    try:
        print(f"Serializing converted parameters to: {ckpt_file_path}")
        ms.save_checkpoint(ms_params_list, ckpt_file_path)
        print("\n[SUCCESS] Conversion complete.")
        print(f"MindSpore checkpoint saved successfully at: {ckpt_file_path}")
    except Exception as e:
        print(f"[CRITICAL] Failed to save MindSpore checkpoint. Error: {e}")
        raise e

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Banyan Model: PyTorch to MindSpore Checkpoint Conversion Utility"
    )
    parser.add_argument(
        '--pytorch_path',
        type=str,
        required=True,
        help="Path to the input PyTorch .pth checkpoint file."
    )
    parser.add_argument(
        '--mindspore_path',
        type=str,
        required=True,
        help="Path to the output MindSpore .ckpt checkpoint file."
    )
    args = parser.parse_args()

    # Ensure the output directory exists
    output_dir = os.path.dirname(args.mindspore_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    convert_pytorch_to_mindspore(args.pytorch_path, args.mindspore_path)