import os
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from transformers import AutoTokenizer

from modeling_modbert import RoPEBertConfig, RoPEBertForMaskedLM

# ==========================================
# VOCABULARY INDICES
# ==========================================
C_IDX = 6  # Index for Unmethylated Cytosine
G_IDX = 7  # Index for Guanine
M_IDX = 9  # Index for Methylated Cytosine (M channel)
# ==========================================

def get_cpg_indices(matrix_slice):
    """Finds indices of the 'C' in CpG dinucleotides within a 510 bp matrix."""
    cpg_indices = []
    for i in range(len(matrix_slice) - 1):
        if np.argmax(matrix_slice[i]) == C_IDX and np.argmax(matrix_slice[i+1]) == G_IDX:
            cpg_indices.append(i)
    return cpg_indices

def run_methylation_gradient(model_dir: str, data_dir: str, output_prefix: str, batch_size: int, num_base_samples: int, min_cpg: int, max_cpg: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading pretrained ModBERT from {model_dir}...")
    
    config = RoPEBertConfig.from_pretrained(model_dir)
    model = RoPEBertForMaskedLM.from_pretrained(model_dir, config=config)
    model.to(device)
    model.eval()

    train_npy_path = os.path.join(data_dir, "train_data.npy")
    start_indices_path = os.path.join(data_dir, "train_start_indices.npy")

    print(f"Opening memmap of {train_npy_path}...")
    train_mmap = np.memmap(train_npy_path, dtype=np.float32, mode='r').reshape(-1, 10)
    
    print(f"Loading valid start indices from {start_indices_path}...")
    valid_starts = np.memmap(start_indices_path, dtype=np.int64, mode='r')
    
    seq_length = 510
    total_len = len(train_mmap)
    
    max_cpg_str = str(max_cpg) if max_cpg is not None else "no maximum"
    print(f"\n--- INITIATING VECTORIZED SEARCH ---")
    print(f"Target: {num_base_samples} sequences containing {min_cpg} to {max_cpg_str} CpGs.")
    
    valid_pool = []
    chunk_size = 5_000_000  # Load 5 million bases at a time for contiguous read speed
    attempts = 0
    
    # 1. Vectorized Search Loop
    while len(valid_pool) < num_base_samples and attempts < 1000:
        attempts += 1
        # Pick a random chunk starting point
        ptr = np.random.randint(0, total_len - chunk_size)
        
        # Load chunk directly to RAM
        chunk = train_mmap[ptr : ptr + chunk_size]
        tokens = np.argmax(chunk, axis=1)
        
        # Boolean array locating all CpGs in the 5-million base chunk
        is_cpg = (tokens[:-1] == C_IDX) & (tokens[1:] == G_IDX)
        
        # Use a rolling sum (convolution) to count CpGs in every possible 510bp window simultaneously
        window = seq_length - 1
        cpg_counts = np.convolve(is_cpg, np.ones(window, dtype=int), mode='valid')
        
        # Filter windows that hit our exact target range
        if max_cpg is not None:
            match_mask = (cpg_counts >= min_cpg) & (cpg_counts <= max_cpg)
        else:
            match_mask = (cpg_counts >= min_cpg)
            
        local_matches = np.where(match_mask)[0]
        
        if len(local_matches) > 0:
            # Convert to global coordinates
            global_matches = ptr + local_matches
            
            # Cross-reference with valid_starts using binary search (insanely fast)
            search_idx = np.searchsorted(valid_starts, global_matches)
            search_idx[search_idx == len(valid_starts)] = len(valid_starts) - 1
            
            is_valid = valid_starts[search_idx] == global_matches
            confirmed_matches = global_matches[is_valid]
            
            valid_pool.extend(confirmed_matches)
            
        if attempts % 5 == 0 or len(valid_pool) >= num_base_samples:
            print(f"Scanned Chunk {attempts} | Total Valid Sequences Found: {len(valid_pool)}")

    if len(valid_pool) < num_base_samples:
        print(f"Warning: Only found {len(valid_pool)} matching sequences after maximum attempts.")
    
    # Shuffle the massive pool and slice the exact requested amount
    np.random.shuffle(valid_pool)
    fast_indices = valid_pool[:num_base_samples]
    
    print("\nExtracting exact sequences from target indices...")
    base_matrices = []
    for start_idx in fast_indices:
        matrix_slice = np.copy(train_mmap[start_idx : start_idx + seq_length])
        cpg_indices = get_cpg_indices(matrix_slice)
        base_matrices.append((matrix_slice, cpg_indices))

    # 2. Gradient Generation
    methylation_levels = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    all_tensors = []
    all_labels = []
    
    print("Generating artificial methylation gradients (overwriting any native methylation)...")
    for base_matrix, cpg_indices in base_matrices:
        for m_level in methylation_levels:
            mod_matrix = np.copy(base_matrix)
            
            # Apply safe fractional redistribution to preserve other base probabilities
            for idx in cpg_indices:
                total_c_prob = mod_matrix[idx, C_IDX] + mod_matrix[idx, M_IDX]
                mod_matrix[idx, M_IDX] = total_c_prob * m_level
                mod_matrix[idx, C_IDX] = total_c_prob * (1.0 - m_level)
            
            full_sample = np.zeros((seq_length + 2, 10), dtype=np.float32)
            full_sample[0, 1] = 1.0   
            full_sample[-1, 2] = 1.0  
            full_sample[1:-1] = mod_matrix
            
            all_tensors.append(full_sample)
            all_labels.append(f"{int(m_level * 100)}%")

    # 3. Model Inference
    tensor_inputs = torch.tensor(np.array(all_tensors, dtype=np.float32))
    attention_masks = torch.ones((tensor_inputs.shape[0], tensor_inputs.shape[1]), dtype=torch.long)
    
    dataset = TensorDataset(tensor_inputs, attention_masks)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    print("Extracting embeddings for Layers 1 through 12 simultaneously...")
    all_embeddings = {layer: [] for layer in range(1, 13)}
    
    with torch.no_grad():
        for batch_inputs, batch_masks in tqdm(dataloader):
            batch_inputs = batch_inputs.to(device)
            batch_masks = batch_masks.to(device)

            outputs = model.bert(
                input_ids=batch_inputs,
                attention_mask=batch_masks,
                output_hidden_states=True,
                return_dict=True
            )

            seq_mask = batch_masks[:, 1:-1].unsqueeze(-1)
            
            for layer in range(1, 13):
                layer_hidden_state = outputs.hidden_states[layer] 
                seq_embeddings = layer_hidden_state[:, 1:-1, :]
                mean_pooled = (seq_embeddings * seq_mask).sum(dim=1) / seq_mask.sum(dim=1).clamp(min=1e-9)
                all_embeddings[layer].append(mean_pooled.cpu().numpy())

    final_labels = np.array(all_labels)
    
    print("Saving extracted embeddings to individual files...")
    for layer in range(1, 13):
        final_embeddings = np.concatenate(all_embeddings[layer], axis=0)
        output_file = f"{output_prefix}_layer_{layer}.npz"
        np.savez_compressed(output_file, embeddings=final_embeddings, labels=final_labels)
        print(f"Saved Layer {layer} -> {output_file} (Shape: {final_embeddings.shape})")

    print("All layers extracted and saved successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True, help="Path to your ModBERT model")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing train_data.npy and train_start_indices.npy")
    parser.add_argument("--output_prefix", type=str, default="methylation_gradient_embeddings", help="Output file prefix")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size for model inference")
    parser.add_argument("--samples", type=int, default=1000, help="Number of base sequences to find")
    parser.add_argument("--min_cpg", type=int, default=1, help="Minimum number of CpG sites the sampled sequences must contain")
    parser.add_argument("--max_cpg", type=int, default=None, help="Maximum number of CpG sites the sampled sequences must contain")
    args = parser.parse_args()

    run_methylation_gradient(args.model_dir, args.data_dir, args.output_prefix, args.batch_size, args.samples, args.min_cpg, args.max_cpg)