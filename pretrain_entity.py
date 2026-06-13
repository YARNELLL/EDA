import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from knowledge_injection import EntityCompressor
from tqdm import tqdm
import csv
from utils.gpu import GPU

class EntityPretrainModel(nn.Module):
    def __init__(self, hidden_size=768, entity_id_dim=256, kg_dim=100, bert_hidden=768, num_entity=32446, num_tokens=8):
        super().__init__()
        self.entity_id_embedding = nn.Embedding(num_entity, entity_id_dim)
        
        # Load embeddings (Assuming paths)
        kg_path = '/data/wuyu/Legommenders/data/embeddings/entity_relation.npy'
        if os.path.exists(kg_path):
             kg_emb = np.load(kg_path)
             self.kg_embedding = nn.Embedding.from_pretrained(torch.from_numpy(kg_emb).float(), freeze=True)
             kg_dim = kg_emb.shape[1]
        else:
             print(f"Warning: KG embedding not found at {kg_path}, using random.")
             self.kg_embedding = nn.Embedding(num_entity, kg_dim)
             
        text_path = '/data/wuyu/Legommenders/data/embeddings/entity_description.npy'
        if os.path.exists(text_path):
             text_emb = np.load(text_path)
             self.text_embedding = nn.Embedding.from_pretrained(torch.from_numpy(text_emb).float(), freeze=True)
             bert_hidden = text_emb.shape[1]
        else:
             print(f"Warning: Text embedding not found at {text_path}, using random.")
             self.text_embedding = nn.Embedding(num_entity, bert_hidden)
             
        self.id_proj = nn.Linear(entity_id_dim, hidden_size)
        self.kg_proj = nn.Linear(kg_dim, hidden_size)
        self.text_proj = nn.Linear(bert_hidden, hidden_size)
        
        self.compressor = EntityCompressor(hidden_size, num_tokens)
        
    def forward(self, entity_ids):
        # View 1: ID
        id_emb = self.entity_id_embedding(entity_ids)
        z_id = self.compressor(self.id_proj(id_emb).unsqueeze(1)) # (B, 1, H) -> (B, N, H)
        
        # View 2: KG
        kg_emb = self.kg_embedding(entity_ids)
        z_kg = self.compressor(self.kg_proj(kg_emb).unsqueeze(1))
        
        # View 3: Text
        text_emb = self.text_embedding(entity_ids)
        z_text = self.compressor(self.text_proj(text_emb).unsqueeze(1))
        
        return z_id, z_kg, z_text

def info_nce_loss(z1, z2, temperature=0.07):
    # z1, z2: (B, N, H)
    # Mean pooling
    z1 = z1.mean(dim=1)
    z2 = z2.mean(dim=1)
    
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    
    # Cosine similarity
    logits = torch.matmul(z1, z2.T) / temperature
    labels = torch.arange(logits.size(0), device=logits.device)
    
    return F.cross_entropy(logits, labels)

class EntityDataset(Dataset):
    def __init__(self, entities):
        self.entities = entities
        
    def __len__(self):
        return len(self.entities)
        
    def __getitem__(self, idx):
        return torch.tensor(self.entities[idx], dtype=torch.long)

def compute_recall(model, dataloader, device):
    model.eval()
    all_z_id = []
    all_z_kg = []
    
    with torch.no_grad():
        for batch in dataloader:
            batch = batch.to(device)
            z_id, z_kg, z_text = model(batch)
            all_z_id.append(z_id.mean(dim=1).cpu())
            all_z_kg.append(z_kg.mean(dim=1).cpu())
            
    z_id = torch.cat(all_z_id)
    z_kg = torch.cat(all_z_kg)
    
    # Calculate Recall@1 (Retrieval ID -> KG)
    # Normalize
    z_id = F.normalize(z_id, dim=1)
    z_kg = F.normalize(z_kg, dim=1)
    
    # Chunking for memory efficiency
    chunk_size = 1000
    correct = 0
    total = len(z_id)
    
    for i in range(0, total, chunk_size):
        end = min(i + chunk_size, total)
        z_id_chunk = z_id[i:end].to(device)
        # Similarity against ALL KG candidates (in validation set)
        # Assuming retrieval from validation set
        z_kg_all = z_kg.to(device)
        
        sim = torch.matmul(z_id_chunk, z_kg_all.T)
        _, indices = sim.topk(1, dim=1)
        
        # Correct index should be i + local_idx
        targets = torch.arange(i, end, device=device).unsqueeze(1)
        correct += (indices == targets).sum().item()
        
    recall = correct / total
    return recall

def main():
    device = torch.device(GPU.auto_choose(torch_format=True))
    print(f"Using device: {device}")
    
    # Hyperparams
    batch_size = 256
    lr = 1e-4
    temperature = 0.07
    patience = 3
    
    model = EntityPretrainModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Data Split
    num_total = model.entity_id_embedding.num_embeddings
    print(f"Total entities: {num_total}")
    indices = np.arange(num_total)
    np.random.shuffle(indices)
    split = int(0.9 * num_total)
    train_indices = indices[:split]
    val_indices = indices[split:]
    
    train_dataset = EntityDataset(train_indices)
    val_dataset = EntityDataset(val_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    best_recall = 0.0
    patience_counter = 0
    
    log_file = open('contrastive_loss.csv', 'w', newline='')
    writer = csv.writer(log_file)
    writer.writerow(['epoch', 'loss', 'recall'])
    
    print("Starting pretraining...")
    for epoch in range(100): # Max epochs
        model.train()
        total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}"):
            batch = batch.to(device)
            optimizer.zero_grad()
            
            z_id, z_kg, z_text = model(batch)
            
            loss = (info_nce_loss(z_id, z_kg, temperature) + 
                    info_nce_loss(z_id, z_text, temperature) + 
                    info_nce_loss(z_kg, z_text, temperature)) / 3
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        
        # Validation
        recall = compute_recall(model, val_loader, device)
        print(f"Epoch {epoch}: Loss={avg_loss:.4f}, Recall@1={recall:.4f}")
        writer.writerow([epoch, avg_loss, recall])
        log_file.flush()
        
        if recall > best_recall + 0.001: # > 0.1% improvement
            best_recall = recall
            patience_counter = 0
            
            # Save
            print(f"Saving best model with Recall@1: {best_recall:.4f}")
            state_dict = {
                'compressor': model.compressor.state_dict(),
                'id_proj': model.id_proj.state_dict(),
                'kg_proj': model.kg_proj.state_dict(),
                'text_proj': model.text_proj.state_dict()
            }
            torch.save(state_dict, 'entity_compressor_pretrain.pt')
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print("Early stopping triggered.")
                break
                
    log_file.close()

if __name__ == '__main__':
    main()
