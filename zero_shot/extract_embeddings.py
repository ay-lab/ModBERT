"""
4_extract_embeddings.py
Loads a pretrained ModBERT model, feeds extracted probabilistic sequences,
and saves hidden state embeddings for a specified layer.
"""

import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoTokenizer

from modeling_modbert import RoPEBertConfig, RoPEBertForMaskedLM


def extract_layer_embeddings(model_dir: str, npz_path: str, target_layer: int, batch_size: int, output_path: str, device: str = "cuda"):
    print(f"Loading pretrained ModBERT from {model_dir}...")
    
    config = RoPEBertConfig.from_pretrained(model_dir)
    model = RoPEBertForMaskedLM.from_pretrained(model_dir, config=config)
    
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    print(f"Loading sampled matrices from {npz_path}...")
    npz_data = np.load(npz_path)
    matrices = npz_data["matrices"]  # Shape: [N, 512, 10]
    labels = npz_data["labels"]

    # Create PyTorch DataLoader
    tensor_inputs = torch.from_numpy(matrices)
    attention_masks = torch.ones((tensor_inputs.shape[0], tensor_inputs.shape[1]), dtype=torch.long)
    
    dataset = TensorDataset(tensor_inputs, attention_masks)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    all_embeddings = []

    print(f"Extracting embeddings for Layer {target_layer}...")
    
    with torch.no_grad():
        for batch_inputs, batch_masks in tqdm(dataloader):
            batch_inputs = batch_inputs.to(device)
            batch_masks = batch_masks.to(device)

            # Forward pass returning hidden states
            outputs = model.bert(
                input_ids=batch_inputs,
                attention_mask=batch_masks,
                output_hidden_states=True,
                return_dict=True
            )

            # outputs.hidden_states is a tuple of shape (num_layers + 1)
            # Index 0 = Embeddings layer; Index 1..N = Transformer Layer 1..N
            layer_hidden_state = outputs.hidden_states[target_layer] # Shape: [batch_size, 512, hidden_size]

            # Pool mean embedding over sequence length (excluding [CLS] and [SEP] special tokens)
            seq_mask = batch_masks[:, 1:-1].unsqueeze(-1)
            seq_embeddings = layer_hidden_state[:, 1:-1, :]
            
            # Mean pooling across valid sequence length
            mean_pooled = (seq_embeddings * seq_mask).sum(dim=1) / seq_mask.sum(dim=1).clamp(min=1e-9)

            all_embeddings.append(mean_pooled.cpu().numpy())

    final_embeddings = np.concatenate(all_embeddings, axis=0)

    print(f"Saving extracted embeddings of shape {final_embeddings.shape} to {output_path}...")
    np.savez_compressed(output_path, embeddings=final_embeddings, labels=labels, layer=target_layer)
    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True, help="Path to pretrained ModBERT model directory")
    parser.add_argument("--npz_data", type=str, required=True, help="Path to sampled_matrices.npz")
    parser.add_argument("--layer", type=int, default=12, help="Layer index from which to extract embeddings (0 to N)")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output", type=str, default="layer_embeddings.npz")
    args = parser.parse_args()

    extract_layer_embeddings(
        model_dir=args.model_dir,
        npz_path=args.npz_data,
        target_layer=args.layer,
        batch_size=args.batch_size,
        output_path=args.output
    )