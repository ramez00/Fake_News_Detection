#!/usr/bin/env python3
"""
================================================================================
CLIP-based Fake News Detection Training Script
================================================================================

DESCRIPTION:
    This script trains a CLIP (Contrastive Language-Image Pre-training) model for 
    detecting fake news using both text and image inputs. It uses the pretrained
    "openai/clip-vit-base-patch32" model from HuggingFace and fine-tunes it for 
    binary/multi-class classification.

KEY DIFFERENCES FROM ViLT:
    - CLIP processes text and images SEPARATELY, then combines embeddings
    - ViLT processes text and images JOINTLY through transformer layers
    - CLIP has stronger zero-shot capabilities
    - CLIP's image encoder is typically more powerful (ViT-based)

KEY FEATURES:
    - Multimodal learning (combines text + images via late fusion)
    - Multiple fusion strategies (concatenation, attention, gated)
    - WandB integration for experiment tracking
    - Early stopping to prevent overfitting
    - Label smoothing regularization
    - Image augmentation for better generalization
    - Cosine annealing learning rate scheduler
    - Support for Fakeddit dataset labels (2-way, 3-way, 6-way)

================================================================================
HOW TO USE THIS SCRIPT
================================================================================

1. INSTALL REQUIRED PACKAGES:
   ```bash
   pip install torch torchvision transformers pandas numpy scikit-learn wandb tqdm pillow
   ```

2. PREPARE YOUR DATASET:
   Same format as ViLT script - CSV with image paths, text, and labels.

3. RUN:
   python train_clip.py

================================================================================
"""

# ==================== IMPORTS ====================
import os
import sys
import random
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import pandas as pd
from pathlib import Path
import numpy as np

from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

import wandb
from tqdm import tqdm

from PIL import Image, ImageEnhance, ImageFilter
import torchvision.transforms as transforms

# HuggingFace Transformers - for CLIP model and processor
from transformers import CLIPProcessor, CLIPModel, CLIPConfig


# ==================== IMAGE AUGMENTATION ====================
class ImageAugmentation:
    """
    Image augmentation class for training data regularization.
    Same as ViLT version - randomly applies transformations.
    """
    
    def __init__(self, p=0.5):
        self.p = p
        
    def __call__(self, image):
        if random.random() > self.p:
            return image
            
        augmentation_type = random.choice(['brightness', 'contrast', 'blur', 'rotate', 'flip'])
        
        if augmentation_type == 'brightness':
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(random.uniform(0.8, 1.2))
        elif augmentation_type == 'contrast':
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(random.uniform(0.8, 1.2))
        elif augmentation_type == 'blur':
            if random.random() < 0.3:
                image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.0)))
        elif augmentation_type == 'rotate':
            angle = random.uniform(-10, 10)
            image = image.rotate(angle, fillcolor=(255, 255, 255))
        elif augmentation_type == 'flip':
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                
        return image


# ==================== CLIP DATASET CLASS ====================
class CLIPDataset(Dataset):
    """
    Custom Dataset class for loading multimodal data for CLIP.
    
    CLIP uses a different processor than ViLT:
    - CLIPProcessor handles text tokenization (max 77 tokens by default)
    - CLIPProcessor handles image preprocessing (224x224 by default)
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing your data
    image_dir : str
        Path to directory containing images
    processor : CLIPProcessor
        HuggingFace CLIP processor
    max_length : int
        Maximum text sequence length (CLIP default is 77)
    is_training : bool
        Whether this is training data
    use_augmentation : bool
        Whether to use image augmentation
    augmentation_prob : float
        Probability of applying augmentation
    """
    
    def __init__(self, df, image_dir, processor, max_length=77, is_training=False, 
                 use_augmentation=True, augmentation_prob=0.5):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.processor = processor
        self.max_length = max_length
        self.is_training = is_training
        self.use_augmentation = use_augmentation and is_training
        self.augmentation = ImageAugmentation(p=augmentation_prob) if self.use_augmentation else None
        
        # Auto-detect columns
        self.image_path_col = self._detect_image_path_column()
        self.text_cols = self._detect_text_columns()
        self.label_col = self._detect_label_column()
        
        print(f"Using '{self.image_path_col}' as image path column")
        print(f"Using text columns: {self.text_cols}")
        print(f"Using '{self.label_col}' as label column")
        print(f"Using max_length: {self.max_length}")
        print(f"Augmentation enabled: {self.use_augmentation}")
        
    def _detect_image_path_column(self):
        """Auto-detect image path column"""
        candidates = ['local_image_path', 'image_path', 'image_file', 'filename', 
                     'image_name', 'image', 'file_path', 'path', 'id']
        for candidate in candidates:
            if candidate in self.df.columns:
                return candidate
        for col in self.df.columns:
            if 'image' in col.lower() or 'path' in col.lower():
                return col
        raise ValueError(f"No image path column found. Available columns: {list(self.df.columns)}")
    
    def _detect_text_columns(self):
        """Auto-detect text columns"""
        # For Fakeddit, 'clean_title' is the main text column
        candidates = [
            ['clean_title'],  # Fakeddit
            ['title', 'text'], 
            ['headline', 'content'],
            ['title', 'body'],
            ['text'], ['content'], ['title'], ['headline'], ['body']
        ]
        for candidate_set in candidates:
            if all(col in self.df.columns for col in candidate_set):
                return candidate_set
        text_cols = []
        for col in self.df.columns:
            if any(keyword in col.lower() for keyword in ['text', 'title', 'content', 'headline', 'body', 'clean']):
                text_cols.append(col)
        if text_cols:
            return text_cols[:2]
        raise ValueError(f"No text columns found. Available columns: {list(self.df.columns)}")
    
    def _detect_label_column(self):
        """Auto-detect label column - supports Fakeddit label types"""
        # Fakeddit specific labels first
        candidates = ['6_way_label', '3_way_label', '2_way_label', 
                     'label', 'class', 'target', 'y', 'fake', 'real']
        for candidate in candidates:
            if candidate in self.df.columns:
                return candidate
        for col in self.df.columns:
            if 'label' in col.lower() or 'class' in col.lower():
                return col
        raise ValueError(f"No label column found. Available columns: {list(self.df.columns)}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # ===== Load Image =====
        try:
            # Try to construct image path
            img_value = row[self.image_path_col]
            
            # For Fakeddit, image might be named by 'id'
            if self.image_path_col == 'id':
                # Try different extensions
                for ext in ['.jpg', '.png', '.jpeg', '.gif']:
                    image_path = os.path.join(self.image_dir, f"{img_value}{ext}")
                    if os.path.exists(image_path):
                        break
            else:
                image_path = os.path.join(self.image_dir, str(img_value))
                if not os.path.exists(image_path):
                    image_path = str(img_value)
            
            if os.path.exists(image_path):
                image = Image.open(image_path).convert('RGB')
                if self.augmentation:
                    image = self.augmentation(image)
            else:
                # Placeholder for missing images
                image = Image.new('RGB', (224, 224), color='white')
                
        except Exception as e:
            print(f"Error loading image at index {idx}: {e}")
            image = Image.new('RGB', (224, 224), color='white')
        
        # ===== Process Text =====
        texts = []
        for col in self.text_cols:
            text = str(row[col]) if pd.notna(row.get(col)) else ""
            texts.append(text)
        combined_text = " ".join(texts).strip()
        if not combined_text:
            combined_text = "No text available"
        
        # ===== Process Label =====
        try:
            label = int(row[self.label_col])
        except (ValueError, KeyError):
            label_val = row[self.label_col]
            if isinstance(label_val, str):
                label_val = label_val.lower()
                if label_val in ['fake', 'false', '1', 'yes']:
                    label = 1
                else:
                    label = 0
            else:
                label = int(label_val) if pd.notna(label_val) else 0
        
        # ===== Process with CLIP Processor =====
        try:
            # CLIP processor handles both text and image
            encoding = self.processor(
                text=combined_text,
                images=image,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            
            # Remove batch dimension
            result = {
                'input_ids': encoding['input_ids'].squeeze(0),
                'attention_mask': encoding['attention_mask'].squeeze(0),
                'pixel_values': encoding['pixel_values'].squeeze(0),
                'labels': torch.tensor(label, dtype=torch.long)
            }
            
            return result
            
        except Exception as e:
            print(f"Error processing item at index {idx}: {e}")
            return {
                'input_ids': torch.zeros(self.max_length, dtype=torch.long),
                'attention_mask': torch.zeros(self.max_length, dtype=torch.long),
                'pixel_values': torch.zeros(3, 224, 224, dtype=torch.float),
                'labels': torch.tensor(label, dtype=torch.long)
            }


# ==================== CLIP MODEL ARCHITECTURES ====================

class CLIPForClassification(nn.Module):
    """
    CLIP model adapted for fake news classification.
    
    Architecture:
    -------------
    1. CLIP Text Encoder → text_embedding (512-dim)
    2. CLIP Vision Encoder → image_embedding (512-dim)
    3. Fusion Layer → combined_embedding
    4. Classification Head → logits
    
    Fusion Strategies:
    - 'concat': Concatenate embeddings [text; image] → 1024-dim
    - 'add': Element-wise addition text + image → 512-dim
    - 'attention': Cross-attention between modalities
    - 'gated': Learnable gating mechanism
    
    Parameters:
    -----------
    model_name : str
        HuggingFace CLIP model identifier
    num_labels : int
        Number of output classes (2, 3, or 6 for Fakeddit)
    dropout_rate : float
        Dropout probability
    fusion : str
        Fusion strategy ('concat', 'add', 'attention', 'gated')
    freeze_clip : bool
        Whether to freeze CLIP backbone (for feature extraction only)
    """
    
    def __init__(self, model_name="openai/clip-vit-base-patch32", num_labels=2, 
                 dropout_rate=0.3, fusion='concat', freeze_clip=False):
        super().__init__()
        
        self.num_labels = num_labels
        self.fusion = fusion
        
        # Load pretrained CLIP model
        self.clip = CLIPModel.from_pretrained(model_name)
        
        # Get embedding dimension (512 for base, 768 for large)
        self.embed_dim = self.clip.config.projection_dim  # 512 for base
        
        # Optionally freeze CLIP backbone
        if freeze_clip:
            for param in self.clip.parameters():
                param.requires_grad = False
            print("CLIP backbone frozen - only training classification head")
        
        # Fusion-specific layers
        if fusion == 'concat':
            classifier_input_dim = self.embed_dim * 2  # 1024
        elif fusion == 'add':
            classifier_input_dim = self.embed_dim  # 512
        elif fusion == 'attention':
            # Cross-attention layer
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=self.embed_dim,
                num_heads=8,
                dropout=dropout_rate,
                batch_first=True
            )
            classifier_input_dim = self.embed_dim * 2
        elif fusion == 'gated':
            # Learnable gate for combining modalities
            self.gate = nn.Sequential(
                nn.Linear(self.embed_dim * 2, self.embed_dim),
                nn.Sigmoid()
            )
            classifier_input_dim = self.embed_dim
        else:
            raise ValueError(f"Unknown fusion type: {fusion}")
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(classifier_input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(256, num_labels)
        )
        
        # Initialize weights
        self._init_weights()
        
        print(f"CLIP Classification Model initialized:")
        print(f"  - Base model: {model_name}")
        print(f"  - Num labels: {num_labels}")
        print(f"  - Fusion strategy: {fusion}")
        print(f"  - Embedding dim: {self.embed_dim}")
        print(f"  - Classifier input: {classifier_input_dim}")
    
    def _init_weights(self):
        """Initialize classification head weights"""
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, input_ids, attention_mask, pixel_values):
        """
        Forward pass through CLIP + classification head.
        
        Args:
            input_ids: Tokenized text (batch_size, seq_len)
            attention_mask: Text attention mask (batch_size, seq_len)
            pixel_values: Processed images (batch_size, 3, 224, 224)
            
        Returns:
            dict with 'logits' and optionally embeddings
        """
        # Get CLIP outputs
        outputs = self.clip(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            return_dict=True
        )
        
        # Get normalized embeddings (512-dim each)
        text_embeds = outputs.text_embeds  # (batch_size, 512)
        image_embeds = outputs.image_embeds  # (batch_size, 512)
        
        # Apply fusion strategy
        if self.fusion == 'concat':
            # Simple concatenation
            combined = torch.cat([text_embeds, image_embeds], dim=1)  # (batch_size, 1024)
            
        elif self.fusion == 'add':
            # Element-wise addition
            combined = text_embeds + image_embeds  # (batch_size, 512)
            
        elif self.fusion == 'attention':
            # Cross-attention: text attends to image
            text_expanded = text_embeds.unsqueeze(1)  # (batch_size, 1, 512)
            image_expanded = image_embeds.unsqueeze(1)  # (batch_size, 1, 512)
            
            attended_text, _ = self.cross_attention(
                query=text_expanded,
                key=image_expanded,
                value=image_expanded
            )
            attended_text = attended_text.squeeze(1)  # (batch_size, 512)
            
            combined = torch.cat([text_embeds, attended_text], dim=1)  # (batch_size, 1024)
            
        elif self.fusion == 'gated':
            # Gated fusion
            concat = torch.cat([text_embeds, image_embeds], dim=1)  # (batch_size, 1024)
            gate_weights = self.gate(concat)  # (batch_size, 512)
            combined = gate_weights * text_embeds + (1 - gate_weights) * image_embeds
        
        # Classification
        logits = self.classifier(combined)
        
        return {
            'logits': logits,
            'text_embeds': text_embeds,
            'image_embeds': image_embeds
        }


class CLIPWithCrossAttention(nn.Module):
    """
    Advanced CLIP model with deeper cross-modal attention.
    
    Uses multiple layers of cross-attention between text and image
    features for richer multimodal understanding.
    """
    
    def __init__(self, model_name="openai/clip-vit-base-patch32", num_labels=2,
                 dropout_rate=0.3, num_attention_layers=2):
        super().__init__()
        
        self.num_labels = num_labels
        
        # Load CLIP
        self.clip = CLIPModel.from_pretrained(model_name)
        self.embed_dim = self.clip.config.projection_dim
        
        # Multiple cross-attention layers
        self.cross_attention_layers = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=self.embed_dim,
                num_heads=8,
                dropout=dropout_rate,
                batch_first=True
            )
            for _ in range(num_attention_layers)
        ])
        
        # Layer norms for attention
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(self.embed_dim)
            for _ in range(num_attention_layers * 2)
        ])
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.embed_dim * 2, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_labels)
        )
    
    def forward(self, input_ids, attention_mask, pixel_values):
        outputs = self.clip(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            return_dict=True
        )
        
        text_embeds = outputs.text_embeds.unsqueeze(1)  # (B, 1, D)
        image_embeds = outputs.image_embeds.unsqueeze(1)  # (B, 1, D)
        
        # Apply cross-attention layers
        for i, attn_layer in enumerate(self.cross_attention_layers):
            # Text attends to image
            text_attended, _ = attn_layer(
                query=text_embeds,
                key=image_embeds,
                value=image_embeds
            )
            text_embeds = self.layer_norms[i*2](text_embeds + text_attended)
            
            # Image attends to text
            image_attended, _ = attn_layer(
                query=image_embeds,
                key=text_embeds,
                value=text_embeds
            )
            image_embeds = self.layer_norms[i*2+1](image_embeds + image_attended)
        
        # Combine and classify
        text_embeds = text_embeds.squeeze(1)
        image_embeds = image_embeds.squeeze(1)
        combined = torch.cat([text_embeds, image_embeds], dim=1)
        
        logits = self.classifier(combined)
        
        return {'logits': logits}


# ==================== COLLATE FUNCTION ====================
def clip_collate_fn(batch):
    """
    Custom collate function for batching CLIP dataset samples.
    """
    input_ids = []
    attention_masks = []
    pixel_values = []
    labels = []
    
    for item in batch:
        input_ids.append(item['input_ids'])
        attention_masks.append(item['attention_mask'])
        pixel_values.append(item['pixel_values'])
        labels.append(item['labels'])
    
    try:
        input_ids = torch.stack(input_ids)
        attention_masks = torch.stack(attention_masks)
        pixel_values = torch.stack(pixel_values)
        labels = torch.stack(labels)
    except RuntimeError as e:
        print(f"Error stacking tensors: {e}")
        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=0)
        attention_masks = pad_sequence(attention_masks, batch_first=True, padding_value=0)
        pixel_values = torch.stack(pixel_values)
        labels = torch.stack(labels)
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_masks,
        'pixel_values': pixel_values,
        'labels': labels
    }


# ==================== TRAINING UTILITIES ====================
class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience=7, min_delta=0.001, restore_best_weights=True, 
                 monitor='val_loss', mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.monitor = monitor
        self.mode = mode
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, current_score, model):
        if self.best_score is None:
            self.best_score = current_score
            self.save_checkpoint(model)
        elif self._is_better(current_score, self.best_score):
            self.best_score = current_score
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False
    
    def _is_better(self, current, best):
        if self.mode == 'min':
            return current < best - self.min_delta
        return current > best + self.min_delta
    
    def save_checkpoint(self, model):
        self.best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}


class LabelSmoothing(nn.Module):
    """Label smoothing loss for regularization."""
    
    def __init__(self, num_classes, smoothing=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        
    def forward(self, pred, target):
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        return torch.mean(torch.sum(-true_dist * F.log_softmax(pred, dim=1), dim=1))


def compute_metrics(predictions, labels):
    """Compute classification metrics."""
    predictions = np.argmax(predictions, axis=1)
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def evaluate_model(model, dataloader, criterion, device, add_noise=False, noise_std=0.01):
    """Evaluate model on a dataset."""
    model.eval()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)
            
            if add_noise:
                noise = torch.randn_like(pixel_values) * noise_std
                pixel_values = pixel_values + noise
            
            outputs = model(input_ids, attention_mask, pixel_values)
            logits = outputs['logits']
            
            loss = criterion(logits, labels)
            total_loss += loss.item()
            
            all_predictions.extend(logits.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    metrics = compute_metrics(np.array(all_predictions), np.array(all_labels))
    
    return avg_loss, metrics


# ==================== MAIN TRAINING FUNCTION ====================
def train_clip_model(
    train_df_path,
    val_df_path,
    test_df_path,
    image_dir,
    model_name="openai/clip-vit-base-patch32",
    num_labels=2,
    batch_size=16,
    learning_rate=2e-5,
    num_epochs=20,
    patience=10,
    max_length=77,
    dropout_rate=0.3,
    weight_decay=0.05,
    warmup_steps=100,
    label_smoothing=0.1,
    gradient_clip_value=1.0,
    use_cosine_scheduler=True,
    augmentation_prob=0.5,
    validation_noise=True,
    fusion='concat',
    freeze_clip=False,
    project_name="clip-fake-news-detection",
    run_name=None
):
    """
    Train a CLIP model for fake news detection.
    
    Parameters:
    -----------
    train_df_path : str
        Path to training CSV/TSV file
    val_df_path : str
        Path to validation CSV/TSV file
    test_df_path : str
        Path to test CSV/TSV file
    image_dir : str
        Directory containing images
    model_name : str
        HuggingFace CLIP model (options below)
    num_labels : int
        Number of classes (2, 3, or 6 for Fakeddit)
    fusion : str
        Fusion strategy: 'concat', 'add', 'attention', 'gated'
    freeze_clip : bool
        If True, only train classification head (faster, less accurate)
        
    Available CLIP models:
    - "openai/clip-vit-base-patch32" (default, fastest)
    - "openai/clip-vit-base-patch16" (better quality)
    - "openai/clip-vit-large-patch14" (best quality, slowest)
    
    Returns:
    --------
    tuple: (model, test_metrics)
    """
    
    # Initialize WandB
    wandb.init(
        project=project_name,
        name=run_name,
        config={
            "model_name": model_name,
            "num_labels": num_labels,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "num_epochs": num_epochs,
            "patience": patience,
            "max_length": max_length,
            "dropout_rate": dropout_rate,
            "weight_decay": weight_decay,
            "fusion": fusion,
            "freeze_clip": freeze_clip
        }
    )
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Load data
    print("Loading data...")
    
    # Support both CSV and TSV files
    if train_df_path.endswith('.tsv'):
        train_df = pd.read_csv(train_df_path, sep='\t')
        val_df = pd.read_csv(val_df_path, sep='\t')
        test_df = pd.read_csv(test_df_path, sep='\t')
    else:
        train_df = pd.read_csv(train_df_path)
        val_df = pd.read_csv(val_df_path)
        test_df = pd.read_csv(test_df_path)
    
    print(f"Train size: {len(train_df)}")
    print(f"Validation size: {len(val_df)}")
    print(f"Test size: {len(test_df)}")
    
    # Initialize CLIP processor
    processor = CLIPProcessor.from_pretrained(model_name)
    
    # Create datasets
    train_dataset = CLIPDataset(
        train_df, image_dir, processor, max_length,
        is_training=True, use_augmentation=True, augmentation_prob=augmentation_prob
    )
    val_dataset = CLIPDataset(
        val_df, image_dir, processor, max_length,
        is_training=False, use_augmentation=False
    )
    test_dataset = CLIPDataset(
        test_df, image_dir, processor, max_length,
        is_training=False, use_augmentation=False
    )
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=clip_collate_fn, num_workers=0, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=clip_collate_fn, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=clip_collate_fn, num_workers=0
    )
    
    # Initialize model
    print("Initializing CLIP model...")
    model = CLIPForClassification(
        model_name=model_name,
        num_labels=num_labels,
        dropout_rate=dropout_rate,
        fusion=fusion,
        freeze_clip=freeze_clip
    )
    model.to(device)
    
    # Log model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer with different LR for CLIP and classifier
    if not freeze_clip:
        optimizer_params = [
            {'params': model.clip.parameters(), 'lr': learning_rate * 0.1},
            {'params': model.classifier.parameters(), 'lr': learning_rate}
        ]
        if hasattr(model, 'cross_attention'):
            optimizer_params.append({'params': model.cross_attention.parameters(), 'lr': learning_rate})
        if hasattr(model, 'gate'):
            optimizer_params.append({'params': model.gate.parameters(), 'lr': learning_rate})
    else:
        optimizer_params = [{'params': model.classifier.parameters(), 'lr': learning_rate}]
    
    optimizer = optim.AdamW(optimizer_params, weight_decay=weight_decay)
    
    # Learning rate scheduler
    total_steps = len(train_loader) * num_epochs
    
    if use_cosine_scheduler:
        warmup_scheduler = optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
        )
        cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps - warmup_steps, eta_min=learning_rate * 0.01
        )
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps]
        )
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3, verbose=True
        )
    
    # Loss function
    if label_smoothing > 0:
        criterion = LabelSmoothing(num_classes=num_labels, smoothing=label_smoothing)
    else:
        criterion = nn.CrossEntropyLoss()
    
    # Early stopping
    early_stopping = EarlyStopping(patience=patience, min_delta=0.001, monitor='val_loss', mode='min')
    
    # Training loop
    print("Starting training...")
    print("=" * 60)
    
    best_val_accuracy = 0
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 50)
        
        # Training phase
        model.train()
        total_train_loss = 0
        train_predictions = []
        train_labels = []
        
        train_pbar = tqdm(train_loader, desc=f"Training Epoch {epoch+1}")
        
        for batch_idx, batch in enumerate(train_pbar):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            
            outputs = model(input_ids, attention_mask, pixel_values)
            logits = outputs['logits']
            
            loss = criterion(logits, labels)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_value)
            
            optimizer.step()
            
            if use_cosine_scheduler:
                scheduler.step()
            
            total_train_loss += loss.item()
            train_predictions.extend(logits.detach().cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
            
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            if batch_idx % 50 == 0:
                wandb.log({
                    "batch_loss": loss.item(),
                    "learning_rate": optimizer.param_groups[0]['lr'],
                    "epoch": epoch,
                    "batch": batch_idx
                })
        
        avg_train_loss = total_train_loss / len(train_loader)
        train_metrics = compute_metrics(np.array(train_predictions), np.array(train_labels))
        
        # Validation phase
        print("Evaluating on validation set...")
        val_loss, val_metrics = evaluate_model(
            model, val_loader, criterion, device,
            add_noise=validation_noise, noise_std=0.01
        )
        
        if not use_cosine_scheduler:
            scheduler.step(val_loss)
        
        # Print results
        print(f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_metrics['accuracy']:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
        
        # Log to WandB
        wandb.log({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "train_accuracy": train_metrics['accuracy'],
            "train_f1": train_metrics['f1'],
            "val_loss": val_loss,
            "val_accuracy": val_metrics['accuracy'],
            "val_f1": val_metrics['f1'],
            "val_precision": val_metrics['precision'],
            "val_recall": val_metrics['recall']
        })
        
        # Save best model
        if val_metrics['accuracy'] > best_val_accuracy:
            best_val_accuracy = val_metrics['accuracy']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_metrics['accuracy'],
                'val_loss': val_loss,
                'config': wandb.config
            }, 'best_clip_model.pth')
            print(f"New best model saved with validation accuracy: {val_metrics['accuracy']:.4f}")
        
        # Early stopping
        if early_stopping(val_loss, model):
            print(f"Early stopping triggered after {epoch+1} epochs")
            break
    
    # Final test evaluation
    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION")
    print("=" * 60)
    
    test_loss, test_metrics = evaluate_model(model, test_loader, criterion, device)
    
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test F1: {test_metrics['f1']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall: {test_metrics['recall']:.4f}")
    
    wandb.log({
        "test_loss": test_loss,
        "test_accuracy": test_metrics['accuracy'],
        "test_f1": test_metrics['f1'],
        "test_precision": test_metrics['precision'],
        "test_recall": test_metrics['recall']
    })
    
    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'test_metrics': test_metrics,
        'config': wandb.config
    }, 'final_clip_model.pth')
    
    print("Models saved: 'best_clip_model.pth' and 'final_clip_model.pth'")
    
    wandb.finish()
    
    return model, test_metrics


# ==================== FAKEDDIT-SPECIFIC TRAINING ====================
def train_clip_fakeddit(
    data_dir,
    image_dir,
    label_type='6_way_label',
    **kwargs
):
    """
    Train CLIP on Fakeddit dataset with appropriate settings.
    
    Parameters:
    -----------
    data_dir : str
        Directory containing train.tsv, validate.tsv, test.tsv
    image_dir : str
        Directory containing downloaded Fakeddit images
    label_type : str
        '2_way_label' (binary), '3_way_label', or '6_way_label' (challenge)
    **kwargs : dict
        Additional arguments passed to train_clip_model
        
    Returns:
    --------
    tuple: (model, test_metrics)
    """
    # Determine number of labels
    num_labels_map = {
        '2_way_label': 2,
        '3_way_label': 3,
        '6_way_label': 6
    }
    num_labels = num_labels_map.get(label_type, 2)
    
    # Default settings optimized for Fakeddit
    default_config = {
        'model_name': "openai/clip-vit-base-patch32",
        'num_labels': num_labels,
        'batch_size': 16,
        'learning_rate': 2e-5,
        'num_epochs': 15,
        'patience': 8,
        'max_length': 77,
        'dropout_rate': 0.3,
        'fusion': 'concat',
        'project_name': f'clip-fakeddit-{label_type}'
    }
    
    # Override with user kwargs
    default_config.update(kwargs)
    
    # Paths
    train_path = os.path.join(data_dir, 'train.tsv')
    val_path = os.path.join(data_dir, 'validate.tsv')
    test_path = os.path.join(data_dir, 'test.tsv')
    
    print(f"Training CLIP on Fakeddit with {label_type} ({num_labels} classes)")
    
    return train_clip_model(
        train_df_path=train_path,
        val_df_path=val_path,
        test_df_path=test_path,
        image_dir=image_dir,
        **default_config
    )


# ==================== USAGE EXAMPLE ====================
if __name__ == "__main__":
    
    # ===== CONFIGURATION =====
    config = {
        # ----- DATA PATHS -----
        "train_df_path": "data/Preprocessed/train.csv",
        "val_df_path": "data/Preprocessed/val.csv",
        "test_df_path": "data/Preprocessed/test.csv",
        "image_dir": "data/images",
        
        # ----- MODEL SETTINGS -----
        "model_name": "openai/clip-vit-base-patch32",  # Options: base-patch32, base-patch16, large-patch14
        "num_labels": 2,  # 2 for binary, 6 for Fakeddit challenge
        "fusion": "concat",  # Options: concat, add, attention, gated
        "freeze_clip": False,  # Set True for faster training (less accurate)
        
        # ----- TRAINING HYPERPARAMETERS -----
        "batch_size": 16,  # CLIP can use larger batches than ViLT (smaller images)
        "learning_rate": 2e-5,
        "num_epochs": 20,
        "patience": 10,
        "max_length": 77,  # CLIP default
        
        # ----- REGULARIZATION -----
        "dropout_rate": 0.3,
        "weight_decay": 0.05,
        "label_smoothing": 0.1,
        "augmentation_prob": 0.5,
        "validation_noise": True,
        
        # ----- LEARNING RATE SCHEDULE -----
        "warmup_steps": 100,
        "gradient_clip_value": 1.0,
        "use_cosine_scheduler": True,
        
        # ----- WANDB -----
        "project_name": "clip-fake-news-detection",
        "run_name": "clip-concat-v1"
    }
    
    print("=" * 70)
    print("CLIP FAKE NEWS DETECTION TRAINING")
    print("=" * 70)
    print("\nConfiguration:")
    print(f"  Model: {config['model_name']}")
    print(f"  Fusion: {config['fusion']}")
    print(f"  Num Labels: {config['num_labels']}")
    print(f"  Batch Size: {config['batch_size']}")
    print(f"  Learning Rate: {config['learning_rate']}")
    print("=" * 70)
    
    try:
        model, test_metrics = train_clip_model(**config)
        
        print("\nTraining completed!")
        print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Test F1 Score: {test_metrics['f1']:.4f}")
        
    except FileNotFoundError as e:
        print(f"\nFile not found: {e}")
        print("Please check your data paths.")
        
    except RuntimeError as e:
        if "CUDA out of memory" in str(e):
            print("\nGPU out of memory! Try:")
            print("  - Reduce batch_size (try 8 or 4)")
            print("  - Use smaller model (clip-vit-base-patch32)")
            print("  - Set freeze_clip=True")
        else:
            raise
    
    # ===== ALTERNATIVE: Train on Fakeddit =====
    """
    # For Fakeddit dataset, use this instead:
    model, metrics = train_clip_fakeddit(
        data_dir=r"D:\\ahmed\\Fake_News_Detection\\data\\fakeddit",
        image_dir=r"D:\\ahmed\\Fake_News_Detection\\Images\\fakeddit_images",
        label_type='6_way_label',  # For the challenge
        batch_size=16,
        fusion='attention'  # Try different fusion strategies
    )
    """
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print("\nSaved models:")
    print("  - best_clip_model.pth (best validation)")
    print("  - final_clip_model.pth (final epoch)")
    print("\nTo use for inference:")
    print("""
    from train_clip import CLIPForClassification
    from transformers import CLIPProcessor
    import torch
    
    # Load model
    model = CLIPForClassification(num_labels=2, fusion='concat')
    checkpoint = torch.load('best_clip_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load processor
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    
    # Prepare input
    from PIL import Image
    image = Image.open("test_image.jpg")
    text = "Your news headline here"
    inputs = processor(text=text, images=image, return_tensors="pt")
    
    # Predict
    with torch.no_grad():
        outputs = model(inputs['input_ids'], inputs['attention_mask'], inputs['pixel_values'])
        prediction = outputs['logits'].argmax(dim=1).item()
    
    print("Fake" if prediction == 1 else "Real")
    """)
