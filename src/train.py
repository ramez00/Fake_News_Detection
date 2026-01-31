#!/usr/bin/env python3
"""
================================================================================
ViLT-based Fake News Detection Training Script
================================================================================

DESCRIPTION:
    This script trains a Vision-and-Language Transformer (ViLT) model for 
    detecting fake news using both text and image inputs. It uses the pretrained
    "dandelin/vilt-b32-mlm" model from HuggingFace and fine-tunes it for 
    binary classification (real vs fake news).

KEY FEATURES:
    - Multimodal learning (combines text + images)
    - WandB integration for experiment tracking
    - Early stopping to prevent overfitting
    - Label smoothing regularization
    - Image augmentation for better generalization
    - Cosine annealing learning rate scheduler
    - Ensemble training support
    - K-Fold cross-validation support

================================================================================
HOW TO USE THIS SCRIPT
================================================================================

1. INSTALL REQUIRED PACKAGES:
   ```bash
   pip install torch torchvision transformers pandas numpy scikit-learn wandb tqdm pillow
   ```

2. PREPARE YOUR DATASET:
   Your dataset should be in CSV format with the following columns:
   
   REQUIRED COLUMNS:
   - Image path column (one of): 'local_image_path', 'image_path', 'image_file', 
                                  'filename', 'image_name', 'image', 'file_path', 'path'
   - Text columns (one or more of): 'title', 'text', 'headline', 'content', 'body'
   - Label column (one of): 'label', 'class', 'target', 'y', 'fake', 'real'
   
   EXAMPLE CSV STRUCTURE:
   ```
   local_image_path,title,text,label
   images/img001.jpg,Breaking News,This is the news content...,0
   images/img002.jpg,Viral Story,This is another story...,1
   ```
   
   LABEL VALUES:
   - 0 = Real news
   - 1 = Fake news
   (Or use string values: 'real'/'fake', 'true'/'false', 'yes'/'no')

3. ORGANIZE YOUR FILES:
   ```
   your_project/
   ├── data/
   │   ├── Preprocessed/
   │   │   ├── train.csv      # Training data
   │   │   ├── val.csv        # Validation data
   │   │   └── test.csv       # Test data
   │   └── images/            # All images referenced in CSVs
   │       ├── img001.jpg
   │       ├── img002.jpg
   │       └── ...
   └── src/
       └── train.py           # This script
   ```

4. CONFIGURE AND RUN:
   
   Option A - Modify the config dictionary at the bottom of this file:
   ```python
   config = {
       "train_df_path": "path/to/your/train.csv",
       "val_df_path": "path/to/your/val.csv",
       "test_df_path": "path/to/your/test.csv",
       "image_dir": "path/to/your/images",
       # ... other settings
   }
   ```
   Then run: python train.py
   
   Option B - Import and call the function directly:
   ```python
   from train import train_vilt_model
   
   model, metrics = train_vilt_model(
       train_df_path="data/train.csv",
       val_df_path="data/val.csv",
       test_df_path="data/test.csv",
       image_dir="data/images",
       batch_size=8,
       num_epochs=20
   )
   ```

5. LOGIN TO WANDB (for experiment tracking):
   ```bash
   wandb login
   ```
   Then enter your API key from https://wandb.ai/authorize

================================================================================
CONFIGURATION PARAMETERS EXPLAINED
================================================================================

BASIC PARAMETERS:
- model_name: HuggingFace model ID (default: "dandelin/vilt-b32-mlm")
- batch_size: Number of samples per batch (reduce if GPU memory error)
- learning_rate: Initial learning rate (1e-5 is good for fine-tuning)
- num_epochs: Maximum training epochs
- max_length: Maximum text sequence length (80 recommended)

REGULARIZATION PARAMETERS (to prevent overfitting):
- dropout_rate: Dropout probability (0.3 = 30% dropout)
- weight_decay: L2 regularization strength
- label_smoothing: Smooth labels to prevent overconfidence (0.1 = 10%)
- augmentation_prob: Probability of applying image augmentation

TRAINING PARAMETERS:
- patience: Epochs to wait before early stopping
- warmup_steps: Number of warmup steps for learning rate
- gradient_clip_value: Maximum gradient norm for clipping
- use_cosine_scheduler: Use cosine annealing (True) or ReduceLROnPlateau (False)

================================================================================
TROUBLESHOOTING COMMON ISSUES
================================================================================

1. CUDA OUT OF MEMORY:
   - Reduce batch_size (try 4 or 2)
   - Reduce max_length (try 64 or 40)
   
2. IMAGE NOT FOUND ERRORS:
   - Check that image_dir path is correct
   - Verify image filenames in CSV match actual files
   - Script will use placeholder white images for missing files
   
3. COLUMN NOT FOUND ERRORS:
   - Check your CSV has the required columns
   - Column names are case-sensitive
   
4. WANDB ERRORS:
   - Run 'wandb login' and enter your API key
   - Or set WANDB_MODE=offline to disable
   
5. SLOW TRAINING:
   - Set num_workers=4 in DataLoader (if you have multiple CPU cores)
   - Use GPU (CUDA) if available

================================================================================
"""

# ==================== IMPORTS ====================
# Standard library imports
import os          # Operating system interface (file paths, environment variables)
import sys         # System-specific parameters and functions
import random      # Random number generation for augmentation and shuffling
import warnings    # Warning control
warnings.filterwarnings('ignore')  # Suppress unnecessary warnings

# Deep learning framework
import torch                        # PyTorch - main deep learning library
import torch.nn as nn              # Neural network modules (layers, loss functions)
import torch.optim as optim        # Optimization algorithms (Adam, SGD, etc.)
import torch.nn.functional as F    # Functional interface for neural network operations
from torch.utils.data import DataLoader  # Data loading utility for batching
from torch.nn.utils.rnn import pad_sequence  # Padding sequences to same length

# Data processing
import pandas as pd       # Data manipulation and CSV reading
from pathlib import Path  # Object-oriented filesystem paths
import numpy as np        # Numerical computing library

# Machine learning utilities
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# Experiment tracking
import wandb  # Weights & Biases - experiment tracking and visualization

# Progress bars
from tqdm import tqdm  # Progress bar for loops

# Image processing
from PIL import Image, ImageEnhance, ImageFilter  # Python Imaging Library
import torchvision.transforms as transforms       # Image transformations

# HuggingFace Transformers - for ViLT model and processor
from transformers import ViltProcessor  # Processes both text and images for ViLT

# ==================== IMAGE AUGMENTATION ====================
# 
# Image augmentation is a regularization technique that artificially increases
# the diversity of training data by applying random transformations to images.
# This helps prevent overfitting by making the model more robust to variations.
#
# WHY USE AUGMENTATION?
# - Increases effective training data size without collecting more data
# - Makes the model robust to lighting changes, rotations, etc.
# - Reduces overfitting on small datasets
# ============================================================

class ImageAugmentation:
    """
    Image augmentation class for training data regularization.
    
    Randomly applies one of several transformations to images during training
    to increase data diversity and prevent overfitting.
    
    Supported augmentations:
    - Brightness adjustment (±20%)
    - Contrast adjustment (±20%)
    - Gaussian blur (subtle)
    - Rotation (±10 degrees)
    - Horizontal flip
    
    Parameters:
    -----------
    p : float (default=0.5)
        Probability of applying augmentation to an image.
        0.5 means 50% of images will be augmented.
        
    Usage:
    ------
    augmenter = ImageAugmentation(p=0.5)
    augmented_image = augmenter(original_image)  # PIL Image
    
    Example:
    --------
    >>> from PIL import Image
    >>> img = Image.open("photo.jpg")
    >>> aug = ImageAugmentation(p=0.7)  # 70% chance of augmentation
    >>> augmented = aug(img)
    """
    
    def __init__(self, p=0.5):
        """
        Initialize augmentation with given probability.
        
        Args:
            p: Probability (0.0 to 1.0) of applying augmentation
        """
        self.p = p  # Store augmentation probability
        
    def __call__(self, image):
        """
        Apply random augmentation to image.
        
        Args:
            image: PIL Image object
            
        Returns:
            PIL Image object (possibly augmented)
        """
        # Randomly decide whether to augment based on probability
        # random.random() returns float between 0 and 1
        if random.random() > self.p:
            return image  # Return original image without augmentation
            
        # Randomly select one augmentation type to apply
        # Using random.choice to pick from list of options
        augmentation_type = random.choice(['brightness', 'contrast', 'blur', 'rotate', 'flip'])
        
        if augmentation_type == 'brightness':
            # Adjust image brightness between 80% and 120% of original
            # Simulates different lighting conditions
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(random.uniform(0.8, 1.2))
            
        elif augmentation_type == 'contrast':
            # Adjust image contrast between 80% and 120% of original
            # Simulates different camera/display settings
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(random.uniform(0.8, 1.2))
            
        elif augmentation_type == 'blur':
            # Apply subtle Gaussian blur (30% chance within this branch)
            # Simulates slight out-of-focus images
            if random.random() < 0.3:
                image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.0)))
                
        elif augmentation_type == 'rotate':
            # Rotate image by random angle between -10 and +10 degrees
            # Simulates tilted camera angles
            # fillcolor fills the corners created by rotation with white
            angle = random.uniform(-10, 10)
            image = image.rotate(angle, fillcolor=(255, 255, 255))
            
        elif augmentation_type == 'flip':
            # Horizontally flip the image (50% chance within this branch)
            # Useful when left-right orientation doesn't affect the label
            if random.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                
        return image  # Return the augmented image


# ==================== DATASET CLASS ====================
#
# The Dataset class is responsible for:
# 1. Loading and parsing your CSV data
# 2. Loading and preprocessing images
# 3. Processing text using the ViLT processor
# 4. Returning properly formatted data for the model
#
# It automatically detects your column names, so you don't need to
# rename your columns to specific names.
# ============================================================

class ViLTDataset:
    """
    Custom Dataset class for loading multimodal (text + image) data for ViLT.
    
    This class handles:
    - Automatic detection of image path, text, and label columns
    - Image loading and preprocessing
    - Text tokenization using ViLT processor
    - Data augmentation (optional, for training only)
    
    The class is designed to be flexible and will automatically detect
    your column names from common naming conventions.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame containing your data (loaded from CSV)
        
    image_dir : str
        Path to directory containing images
        
    processor : ViltProcessor
        HuggingFace ViLT processor for tokenization and image processing
        
    max_length : int (default=80)
        Maximum text sequence length. Longer texts will be truncated.
        
    is_training : bool (default=False)
        Whether this is training data. Affects augmentation behavior.
        
    use_augmentation : bool (default=True)
        Whether to use image augmentation (only applies if is_training=True)
        
    augmentation_prob : float (default=0.5)
        Probability of applying augmentation to each image
        
    Usage:
    ------
    >>> processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-mlm")
    >>> train_df = pd.read_csv("train.csv")
    >>> dataset = ViLTDataset(train_df, "images/", processor, is_training=True)
    >>> sample = dataset[0]  # Get first sample
    
    Required DataFrame Columns:
    --------------------------
    1. Image path: One of ['local_image_path', 'image_path', 'image_file', 
                           'filename', 'image_name', 'image', 'file_path', 'path']
    2. Text: One or more of ['title', 'text', 'headline', 'content', 'body']
    3. Label: One of ['label', 'class', 'target', 'y', 'fake', 'real']
    """
    
    def __init__(self, df, image_dir, processor, max_length=80, is_training=False, 
                 use_augmentation=True, augmentation_prob=0.5):
        """
        Initialize the dataset with data and configuration.
        
        Args:
            df: pandas DataFrame with your data
            image_dir: Path to folder containing images
            processor: ViltProcessor instance
            max_length: Max text length (tokens)
            is_training: True for training set, False for val/test
            use_augmentation: Enable/disable augmentation
            augmentation_prob: Probability of augmenting each image
        """
        # Reset DataFrame index to ensure sequential access
        self.df = df.reset_index(drop=True)
        
        # Store configuration
        self.image_dir = image_dir          # Base directory for images
        self.processor = processor          # ViLT processor for text+image
        self.max_length = max_length        # Max text sequence length
        self.is_training = is_training      # Training mode flag
        
        # Only use augmentation during training
        self.use_augmentation = use_augmentation and is_training
        
        # Initialize image augmentation (only if enabled and training)
        self.augmentation = ImageAugmentation(p=augmentation_prob) if self.use_augmentation else None
        
        # Auto-detect column names from the DataFrame
        # This makes the dataset flexible with different CSV structures
        self.image_path_col = self._detect_image_path_column()
        self.text_cols = self._detect_text_columns()
        self.label_col = self._detect_label_column()
        
        # Print detected configuration for user verification
        print(f"Using '{self.image_path_col}' as image path column")
        print(f"Using text columns: {self.text_cols}")
        print(f"Using '{self.label_col}' as label column")
        print(f"Using max_length: {self.max_length}")
        print(f"Augmentation enabled: {self.use_augmentation}")
        
    def _detect_image_path_column(self):
        """
        Automatically detect which column contains image file paths.
        
        Searches for common column names used for image paths.
        If no exact match found, searches for columns containing 'image' or 'path'.
        
        Returns:
            str: Name of the detected image path column
            
        Raises:
            ValueError: If no suitable column is found
        """
        # List of common column names for image paths (in priority order)
        candidates = ['local_image_path', 'image_path', 'image_file', 'filename', 
                     'image_name', 'image', 'file_path', 'path']
        
        # First, try exact matches
        for candidate in candidates:
            if candidate in self.df.columns:
                return candidate
                
        # If no exact match, look for partial matches
        for col in self.df.columns:
            if 'image' in col.lower() or 'path' in col.lower():
                return col
                
        # No suitable column found - raise error with helpful message
        raise ValueError(f"No image path column found. Available columns: {list(self.df.columns)}")
    
    def _detect_text_columns(self):
        """
        Automatically detect which columns contain text content.
        
        Tries to find common combinations of text columns (title+text, etc.)
        Falls back to any column with text-related keywords.
        
        Returns:
            list: Names of detected text columns
            
        Raises:
            ValueError: If no suitable columns are found
        """
        # Common combinations of text columns (in priority order)
        # We try multi-column combinations first for richer text
        candidates = [
            ['title', 'text'],           # Most common: title + body text
            ['headline', 'content'],     # Alternative naming
            ['title', 'body'],           # Another variation
            ['text'],                    # Single column fallbacks
            ['content'], 
            ['title'], 
            ['headline'], 
            ['body']
        ]
        
        # Try each combination
        for candidate_set in candidates:
            if all(col in self.df.columns for col in candidate_set):
                return candidate_set
                
        # Fallback: find any column with text-related keywords
        text_cols = []
        for col in self.df.columns:
            if any(keyword in col.lower() for keyword in ['text', 'title', 'content', 'headline', 'body']):
                text_cols.append(col)
                
        if text_cols:
            return text_cols[:2]  # Return up to 2 columns
            
        raise ValueError(f"No text columns found. Available columns: {list(self.df.columns)}")
    
    def _detect_label_column(self):
        """
        Automatically detect which column contains the target labels.
        
        Returns:
            str: Name of the detected label column
            
        Raises:
            ValueError: If no suitable column is found
        """
        # Common names for label columns
        candidates = ['label', 'class', 'target', 'y', 'fake', 'real']
        
        # Try exact matches first
        for candidate in candidates:
            if candidate in self.df.columns:
                return candidate
                
        # Partial match as fallback
        for col in self.df.columns:
            if 'label' in col.lower() or 'class' in col.lower():
                return col
                
        raise ValueError(f"No label column found. Available columns: {list(self.df.columns)}")
    
    def __len__(self):
        """
        Return the total number of samples in the dataset.
        
        Required by PyTorch DataLoader.
        """
        return len(self.df)
    
    def __getitem__(self, idx):
        """
        Get a single sample by index.
        
        This method is called by the DataLoader to fetch individual samples.
        It loads the image, processes the text, and returns all tensors
        needed by the model.
        
        Args:
            idx: Integer index of the sample to fetch
            
        Returns:
            dict: Dictionary containing:
                - input_ids: Tokenized text (tensor)
                - attention_mask: Mask for valid tokens (tensor)
                - token_type_ids: Token type IDs (tensor)
                - pixel_values: Processed image (tensor)
                - pixel_mask: Mask for image regions (tensor)
                - labels: Target label (tensor)
        """
        # Get the row from DataFrame
        row = self.df.iloc[idx]
        
        # ===== STEP 1: Load and process image =====
        try:
            # Try combining image_dir with the image path from CSV
            image_path = os.path.join(self.image_dir, row[self.image_path_col])
            
            # If combined path doesn't exist, try using the path as-is
            # (in case CSV contains absolute paths)
            if not os.path.exists(image_path):
                image_path = row[self.image_path_col]
                
            # If still doesn't exist, use a placeholder image
            if not os.path.exists(image_path):
                image = Image.new('RGB', (384, 384), color='white')
                print(f"Warning: Image not found: {image_path}, using placeholder")
            else:
                # Load image and convert to RGB (in case it's grayscale or RGBA)
                image = Image.open(image_path).convert('RGB')
                
                # Resize to ViLT's expected size (384x384)
                # LANCZOS provides high-quality downsampling
                image = image.resize((384, 384), Image.Resampling.LANCZOS)
                
                # Apply augmentation during training
                if self.augmentation:
                    image = self.augmentation(image)
                    
        except Exception as e:
            # Handle any image loading errors gracefully
            print(f"Error loading image at index {idx}: {e}")
            image = Image.new('RGB', (384, 384), color='white')
        
        # ===== STEP 2: Process text =====
        texts = []
        for col in self.text_cols:
            # Get text from each column, handling NaN values
            text = str(row[col]) if pd.notna(row[col]) else ""
            texts.append(text)
            
        # Combine all text columns with space separator
        combined_text = " ".join(texts).strip()
        
        # Ensure we have some text (processor requires non-empty input)
        if not combined_text:
            combined_text = "No text available"
        
        # ===== STEP 3: Process label =====
        try:
            # Try direct integer conversion
            label = int(row[self.label_col])
        except (ValueError, KeyError):
            # Handle string labels or other formats
            label_val = row[self.label_col]
            if isinstance(label_val, str):
                label_val = label_val.lower()
                # Map string labels to integers
                # 1 = Fake, 0 = Real
                if label_val in ['fake', 'false', '1', 'yes']:
                    label = 1
                else:
                    label = 0
            else:
                label = int(label_val) if pd.notna(label_val) else 0
        
        # ===== STEP 4: Process with ViLT processor =====
        try:
            # The ViLT processor handles both image and text processing
            # - Normalizes and converts image to tensor
            # - Tokenizes text
            # - Creates attention masks
            encoding = self.processor(
                images=image,           # PIL Image
                text=combined_text,     # String
                padding="max_length",   # Pad to max_length
                truncation=True,        # Truncate if longer than max_length
                max_length=self.max_length,
                return_tensors="pt"     # Return PyTorch tensors
            )
            
            # Remove batch dimension (processor adds it by default)
            # We want shape (seq_len,) not (1, seq_len)
            for key in encoding:
                if encoding[key].dim() > 1:
                    encoding[key] = encoding[key].squeeze(0)
            
            # Add label to the encoding dictionary
            encoding['labels'] = torch.tensor(label, dtype=torch.long)
            
            return encoding
        
        except Exception as e:
            # Return zero tensors if processing fails
            # This ensures training can continue even with some bad samples
            print(f"Error processing item at index {idx}: {e}")
            return {
                'input_ids': torch.zeros(self.max_length, dtype=torch.long),
                'attention_mask': torch.zeros(self.max_length, dtype=torch.long),
                'token_type_ids': torch.zeros(self.max_length, dtype=torch.long),
                'pixel_values': torch.zeros(3, 384, 384, dtype=torch.float),
                'pixel_mask': torch.ones(384, 384, dtype=torch.long),
                'labels': torch.tensor(label, dtype=torch.long)
            }
    
    def get_column_info(self):
        """
        Get information about detected columns.
        
        Useful for debugging and verification.
        
        Returns:
            dict: Information about column mappings
        """
        return {
            'image_path_column': self.image_path_col,
            'text_columns': self.text_cols,
            'label_column': self.label_col,
            'total_columns': list(self.df.columns)
        }


# ==================== MODEL ARCHITECTURE ====================
#
# The model uses a pretrained ViLT (Vision-and-Language Transformer)
# as the backbone and adds a custom classification head on top.
#
# ViLT Architecture Overview:
# - Takes both image patches and text tokens as input
# - Processes them jointly through transformer layers
# - Produces a unified multimodal representation
#
# Our additions:
# - Custom classification head with dropout and batch norm
# - Enhanced regularization to prevent overfitting
# ============================================================

class ViltWithGroundingFixed(nn.Module):
    """
    Custom ViLT model for fake news classification.
    
    This class wraps the pretrained ViLT model and adds:
    1. A custom classification head for binary classification
    2. Enhanced dropout for regularization
    3. Batch normalization for training stability
    4. Proper weight initialization
    
    Model Architecture:
    ------------------
    Input (text + image) 
        ↓
    ViLT Encoder (pretrained, 12 transformer layers)
        ↓
    Pooled Output (768-dim vector)
        ↓
    Classification Head:
        - Dropout (30%)
        - Linear: 768 → 512
        - BatchNorm1d
        - ReLU
        - Dropout (30%)
        - Linear: 512 → 256
        - BatchNorm1d
        - ReLU
        - Dropout (15%)
        - Linear: 256 → 2 (real/fake)
    
    Parameters:
    -----------
    model_name : str
        HuggingFace model identifier (default: "dandelin/vilt-b32-mlm")
        
    num_labels : int
        Number of output classes (default: 2 for binary classification)
        
    dropout_rate : float
        Dropout probability for regularization (default: 0.3)
        
    Usage:
    ------
    >>> model = ViltWithGroundingFixed(dropout_rate=0.3)
    >>> model.to(device)
    >>> outputs = model(input_ids, attention_mask, pixel_values, pixel_mask)
    >>> logits = outputs['logits']  # Shape: (batch_size, num_labels)
    """
    
    def __init__(self, model_name="dandelin/vilt-b32-mlm", num_labels=2, dropout_rate=0.3):
        """
        Initialize the model with pretrained ViLT and custom classification head.
        
        Args:
            model_name: HuggingFace model ID for pretrained ViLT
            num_labels: Number of classification labels (2 for fake/real)
            dropout_rate: Dropout probability for regularization
        """
        super().__init__()
        
        # Import HuggingFace model and config classes
        from transformers import ViltModel, ViltConfig
        
        self.num_labels = num_labels
        
        # Load pretrained configuration and modify dropout settings
        config = ViltConfig.from_pretrained(model_name)
        config.hidden_dropout_prob = dropout_rate           # Dropout after hidden layers
        config.attention_probs_dropout_prob = dropout_rate  # Dropout in attention
        
        # Load pretrained ViLT model with modified config
        # This downloads the model weights from HuggingFace Hub
        self.vilt = ViltModel.from_pretrained(model_name, config=config)
        
        # ===== FIX: Update position embedding buffer for longer sequences =====
        # The default ViLT has max_position_embeddings=40, we need 80
        max_seq_len = 80
        
        # Register new position_ids buffer
        self.vilt.embeddings.text_embeddings.register_buffer(
            "position_ids", 
            torch.arange(max_seq_len).expand((1, -1)),  # Shape: (1, 80)
            persistent=False  # Don't save in state_dict
        )
        
        # Also update token_type_ids buffer if it exists
        if hasattr(self.vilt.embeddings.text_embeddings, 'token_type_ids'):
            self.vilt.embeddings.text_embeddings.register_buffer(
                "token_type_ids",
                torch.zeros(1, max_seq_len, dtype=torch.long),
                persistent=False
            )
        
        # ===== Classification Head =====
        # Multi-layer classifier with regularization
        # Input: pooled_output (768-dim from ViLT)
        # Output: logits (2-dim for binary classification)
        self.classifier = nn.Sequential(
            # Layer 1: 768 → 512
            nn.Dropout(dropout_rate),           # Regularization
            nn.Linear(self.vilt.config.hidden_size, 512),  # hidden_size = 768
            nn.BatchNorm1d(512),                # Normalize activations
            nn.ReLU(),                          # Non-linearity
            
            # Layer 2: 512 → 256
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            
            # Output layer: 256 → num_labels
            nn.Dropout(dropout_rate * 0.5),     # Less dropout before output
            nn.Linear(256, num_labels)
        )
        
        # Initialize weights properly for better convergence
        self._init_weights()
    
    def _init_weights(self):
        """
        Initialize classification head weights using Xavier initialization.
        
        Xavier/Glorot initialization helps with training stability by
        keeping the variance of activations consistent across layers.
        """
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                # Xavier uniform initialization for weights
                nn.init.xavier_uniform_(module.weight)
                # Zero initialization for biases
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, input_ids, attention_mask, pixel_values, pixel_mask=None):
        """
        Forward pass through the model.
        
        Args:
            input_ids: Tokenized text input, shape (batch_size, seq_len)
            attention_mask: Mask for valid tokens, shape (batch_size, seq_len)
            pixel_values: Processed image, shape (batch_size, 3, 384, 384)
            pixel_mask: Mask for image regions, shape (batch_size, 384, 384)
            
        Returns:
            dict with 'logits' key containing classification logits
            Shape: (batch_size, num_labels)
        """
        # Ensure sequence length doesn't exceed our max
        max_len = 80
        if input_ids.size(-1) > max_len:
            input_ids = input_ids[:, :max_len]
            attention_mask = attention_mask[:, :max_len]
        
        # Pass through ViLT encoder
        # This processes both text and image jointly through transformer layers
        outputs = self.vilt(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
            return_dict=True
        )
        
        # Get pooled output (representation of [CLS] token)
        # Shape: (batch_size, 768)
        pooled_output = outputs.pooler_output
        
        # Pass through classification head
        # Shape: (batch_size, num_labels)
        logits = self.classifier(pooled_output)
        
        return {'logits': logits}


# ==================== COLLATE FUNCTION ====================
#
# The collate function is used by the DataLoader to combine individual
# samples into batches. Since different samples might have slightly
# different tensor shapes, we need custom logic to handle this.
# ============================================================

def vilt_collate_fn(batch):
    """
    Custom collate function for batching ViLT dataset samples.
    
    This function:
    1. Collects individual samples from the batch
    2. Handles mismatched tensor sizes gracefully
    3. Stacks tensors into proper batch format
    4. Resizes images if needed (should be rare with proper preprocessing)
    
    Why do we need a custom collate function?
    - PyTorch's default collate expects all tensors to have the same shape
    - Some samples might have different sizes due to processing errors
    - We want graceful error handling instead of crashes
    
    Args:
        batch: List of dictionaries from ViLTDataset.__getitem__
        
    Returns:
        dict: Batched tensors ready for model input
            - input_ids: (batch_size, seq_len)
            - attention_mask: (batch_size, seq_len)
            - token_type_ids: (batch_size, seq_len)
            - pixel_values: (batch_size, 3, 384, 384)
            - pixel_mask: (batch_size, 384, 384)
            - labels: (batch_size,)
    """
    # Initialize lists to collect tensors from each sample
    input_ids = []       # Tokenized text
    attention_masks = [] # Which tokens are real (not padding)
    token_type_ids = []  # Token type information
    pixel_values = []    # Image tensors
    pixel_masks = []     # Image region masks
    labels = []          # Target labels
    
    # Extract tensors from each sample in the batch
    for item in batch:
        input_ids.append(item['input_ids'])
        attention_masks.append(item['attention_mask'])
        token_type_ids.append(item['token_type_ids'])
        pixel_values.append(item['pixel_values'])
        pixel_masks.append(item['pixel_mask'])
        labels.append(item['labels'])
    
    # ===== Stack text tensors =====
    try:
        # Try simple stacking (works if all tensors have same shape)
        input_ids = torch.stack(input_ids)
        attention_masks = torch.stack(attention_masks)
        token_type_ids = torch.stack(token_type_ids)
        labels = torch.stack(labels)
    except RuntimeError as e:
        # If shapes don't match, use padding
        print(f"Error stacking text tensors: {e}")
        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=0)
        attention_masks = pad_sequence(attention_masks, batch_first=True, padding_value=0)
        token_type_ids = pad_sequence(token_type_ids, batch_first=True, padding_value=0)
        labels = torch.stack(labels)  # Labels should always be same shape
    
    # ===== Process image tensors =====
    target_size = (3, 384, 384)  # Expected image shape
    processed_pixel_values = []
    processed_pixel_masks = []
    
    for pv, pm in zip(pixel_values, pixel_masks):
        # Ensure image has correct shape
        if pv.shape != target_size:
            if len(pv.shape) == 3:
                # Resize if wrong dimensions
                pv = F.interpolate(
                    pv.unsqueeze(0),  # Add batch dim for interpolate
                    size=(384, 384), 
                    mode='bilinear', 
                    align_corners=False
                ).squeeze(0)  # Remove batch dim
            else:
                # Create zeros if shape is completely wrong
                pv = torch.zeros(target_size)
        
        # Ensure mask has correct shape
        target_mask_size = (384, 384)
        if pm.shape != target_mask_size:
            if len(pm.shape) == 2:
                # Resize mask
                pm = F.interpolate(
                    pm.unsqueeze(0).unsqueeze(0).float(),  # Add batch and channel dims
                    size=(384, 384), 
                    mode='nearest'
                ).squeeze().long()  # Remove extra dims, convert to long
            else:
                # Create ones (all valid) if shape is wrong
                pm = torch.ones(target_mask_size, dtype=torch.long)
        
        processed_pixel_values.append(pv)
        processed_pixel_masks.append(pm)
    
    # ===== Stack image tensors =====
    try:
        pixel_values = torch.stack(processed_pixel_values)
        pixel_masks = torch.stack(processed_pixel_masks)
    except RuntimeError as e:
        # Fallback: create zero tensors if stacking fails
        print(f"Error stacking image tensors: {e}")
        batch_size = len(processed_pixel_values)
        pixel_values = torch.zeros(batch_size, 3, 384, 384)
        pixel_masks = torch.ones(batch_size, 384, 384, dtype=torch.long)
    
    # Return batched dictionary
    return {
        'input_ids': input_ids,
        'attention_mask': attention_masks,
        'token_type_ids': token_type_ids,
        'pixel_values': pixel_values,
        'pixel_mask': pixel_masks,
        'labels': labels
    }


# ==================== TRAINING UTILITIES ====================
#
# This section contains helper classes and functions for training:
# - EarlyStopping: Stops training when validation performance plateaus
# - LabelSmoothing: Regularization technique to prevent overconfidence
# - compute_metrics: Calculate accuracy, precision, recall, F1
# - evaluate_model: Run model on validation/test set
# ============================================================

class EarlyStopping:
    """
    Early stopping to prevent overfitting.
    
    Monitors a metric (e.g., validation loss) and stops training if it
    doesn't improve for a specified number of epochs (patience).
    
    Why use early stopping?
    - Prevents overfitting by stopping before the model memorizes training data
    - Saves training time by avoiding unnecessary epochs
    - Automatically finds the optimal number of training epochs
    
    Parameters:
    -----------
    patience : int
        Number of epochs to wait for improvement before stopping
        
    min_delta : float
        Minimum change to qualify as an improvement
        
    restore_best_weights : bool
        If True, restore model to best weights when stopping
        
    monitor : str
        Metric to monitor (e.g., 'val_loss')
        
    mode : str
        'min' if lower is better (loss), 'max' if higher is better (accuracy)
        
    Usage:
    ------
    >>> early_stopping = EarlyStopping(patience=5)
    >>> for epoch in range(100):
    ...     train(model)
    ...     val_loss = validate(model)
    ...     if early_stopping(val_loss, model):
    ...         print("Early stopping!")
    ...         break
    """
    
    def __init__(self, patience=7, min_delta=0.001, restore_best_weights=True, 
                 monitor='val_loss', mode='min'):
        """
        Initialize early stopping.
        
        Args:
            patience: Epochs to wait before stopping
            min_delta: Minimum improvement threshold
            restore_best_weights: Whether to restore best model on stop
            monitor: Metric name being monitored
            mode: 'min' for loss (lower=better), 'max' for accuracy (higher=better)
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.monitor = monitor
        self.mode = mode
        
        # State tracking
        self.best_score = None      # Best metric value seen
        self.counter = 0            # Epochs since last improvement
        self.best_weights = None    # Saved model weights at best score
        
    def __call__(self, current_score, model):
        """
        Check if training should stop.
        
        Args:
            current_score: Current epoch's metric value
            model: The model being trained
            
        Returns:
            bool: True if training should stop, False otherwise
        """
        if self.best_score is None:
            # First epoch - initialize
            self.best_score = current_score
            self.save_checkpoint(model)
        elif self._is_better(current_score, self.best_score):
            # Improvement found - reset counter
            self.best_score = current_score
            self.counter = 0
            self.save_checkpoint(model)
        else:
            # No improvement - increment counter
            self.counter += 1
            
        # Check if patience exceeded
        if self.counter >= self.patience:
            if self.restore_best_weights:
                # Restore model to best weights
                model.load_state_dict(self.best_weights)
            return True  # Signal to stop training
            
        return False  # Continue training
    
    def _is_better(self, current, best):
        """
        Check if current score is better than best score.
        
        Takes into account the mode (min/max) and min_delta threshold.
        """
        if self.mode == 'min':
            # For loss: lower is better
            return current < best - self.min_delta
        else:
            # For accuracy: higher is better
            return current > best + self.min_delta
    
    def save_checkpoint(self, model):
        """Save current model weights."""
        self.best_weights = model.state_dict().copy()


class LabelSmoothing(nn.Module):
    """
    Label smoothing loss for regularization.
    
    Instead of using hard labels (0 or 1), label smoothing uses soft labels
    (e.g., 0.1 and 0.9) which prevents the model from becoming overconfident.
    
    Why use label smoothing?
    - Prevents the model from outputting extremely confident predictions
    - Acts as a regularizer to improve generalization
    - Helps when labels might be noisy
    
    Example:
    --------
    Without smoothing: [0, 1] → model predicts [0.01, 0.99]
    With smoothing (0.1): [0.1, 0.9] → model predicts [0.05, 0.95]
    
    Parameters:
    -----------
    num_classes : int
        Number of classes (2 for binary classification)
        
    smoothing : float
        Smoothing factor (0.1 = 10% label smoothing)
        Higher values = more regularization
        
    Usage:
    ------
    >>> criterion = LabelSmoothing(num_classes=2, smoothing=0.1)
    >>> loss = criterion(logits, labels)
    """
    
    def __init__(self, num_classes, smoothing=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        
    def forward(self, pred, target):
        """
        Compute label smoothing loss.
        
        Args:
            pred: Model predictions (logits), shape (batch_size, num_classes)
            target: True labels, shape (batch_size,)
            
        Returns:
            Scalar loss value
        """
        with torch.no_grad():
            # Create smoothed label distribution
            true_dist = torch.zeros_like(pred)
            # Fill all classes with smoothing / (num_classes - 1)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            # Set true class to 1 - smoothing
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
            
        # Compute cross-entropy with soft labels
        # This is equivalent to KL divergence between true_dist and predictions
        return torch.mean(torch.sum(-true_dist * F.log_softmax(pred, dim=1), dim=1))


def compute_metrics(predictions, labels):
    """
    Compute classification metrics from predictions and labels.
    
    Calculates standard classification metrics using scikit-learn.
    
    Args:
        predictions: Model output logits, shape (n_samples, n_classes)
        labels: True labels, shape (n_samples,)
        
    Returns:
        dict: Dictionary containing:
            - accuracy: Overall accuracy
            - precision: Weighted precision
            - recall: Weighted recall
            - f1: Weighted F1 score
            
    Note:
        Weighted averaging is used for precision/recall/F1 to handle
        class imbalance (more weight to larger classes).
    """
    # Convert logits to predicted classes
    predictions = np.argmax(predictions, axis=1)
    
    # Calculate metrics
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted'
    )
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def evaluate_model(model, dataloader, criterion, device, add_noise=False, noise_std=0.01):
    """
    Evaluate model on a dataset (validation or test).
    
    Runs the model in evaluation mode (no gradient computation, dropout disabled)
    and calculates loss and metrics.
    
    Args:
        model: The PyTorch model to evaluate
        dataloader: DataLoader for the evaluation dataset
        criterion: Loss function
        device: Device to run on (cuda/cpu)
        add_noise: Whether to add noise to images (robustness testing)
        noise_std: Standard deviation of noise to add
        
    Returns:
        tuple: (average_loss, metrics_dict)
        
    Note:
        Adding noise during validation helps test model robustness.
        The model should still perform well with slight perturbations.
    """
    # Set model to evaluation mode
    # - Disables dropout
    # - Uses running statistics for batch norm
    model.eval()
    
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    # Disable gradient computation for efficiency
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move all batch tensors to device (GPU/CPU)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            pixel_mask = batch['pixel_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Optionally add noise to test robustness
            if add_noise:
                noise = torch.randn_like(pixel_values) * noise_std
                pixel_values = pixel_values + noise
            
            # Forward pass through model
            outputs = model(input_ids, attention_mask, pixel_values, pixel_mask)
            logits = outputs['logits']
            
            # Calculate loss
            loss = criterion(logits, labels)
            total_loss += loss.item()
            
            # Store predictions and labels for metric calculation
            all_predictions.extend(logits.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate average loss and metrics
    avg_loss = total_loss / len(dataloader)
    metrics = compute_metrics(np.array(all_predictions), np.array(all_labels))
    
    return avg_loss, metrics


# ==================== MAIN TRAINING FUNCTION ====================
#
# This is the core function that orchestrates the entire training process:
# 1. Loads data from CSV files
# 2. Creates datasets and data loaders
# 3. Initializes model, optimizer, and scheduler
# 4. Runs the training loop with validation
# 5. Saves checkpoints and logs metrics to WandB
# 6. Evaluates on test set after training
# ============================================================

def train_vilt_model(
    train_df_path,       # Path to training CSV
    val_df_path,         # Path to validation CSV
    test_df_path,        # Path to test CSV
    image_dir,           # Directory containing images
    model_name="dandelin/vilt-b32-mlm",  # HuggingFace model ID
    batch_size=8,        # Samples per batch (reduce if OOM)
    learning_rate=1e-5,  # Initial learning rate (1e-5 is good for fine-tuning)
    num_epochs=20,       # Maximum training epochs
    patience=10,         # Early stopping patience
    max_length=80,       # Max text sequence length
    dropout_rate=0.3,    # Dropout probability (0.3 = 30%)
    weight_decay=0.05,   # L2 regularization strength
    warmup_steps=100,    # Learning rate warmup steps
    label_smoothing=0.1, # Label smoothing factor (0 to disable)
    gradient_clip_value=1.0,  # Max gradient norm
    use_cosine_scheduler=True,  # Use cosine annealing LR schedule
    augmentation_prob=0.5,      # Image augmentation probability
    validation_noise=True,       # Add noise during validation
    project_name="vilt-fake-news-detection",  # WandB project name
    run_name=None        # WandB run name (auto-generated if None)
):
    """
    Train a ViLT model for fake news detection.
    
    This is the main entry point for training. It handles:
    - Data loading and preprocessing
    - Model initialization
    - Training loop with validation
    - Early stopping
    - Model checkpointing
    - Logging to Weights & Biases
    
    Parameters:
    -----------
    train_df_path : str
        Path to training CSV file
        
    val_df_path : str
        Path to validation CSV file
        
    test_df_path : str
        Path to test CSV file
        
    image_dir : str
        Directory containing all images referenced in CSVs
        
    model_name : str
        HuggingFace model identifier (default: "dandelin/vilt-b32-mlm")
        
    batch_size : int
        Number of samples per batch. Reduce if you get CUDA out of memory errors.
        Recommended: 8 for 16GB GPU, 4 for 8GB GPU, 2 for 6GB GPU
        
    learning_rate : float
        Initial learning rate. 1e-5 is good for fine-tuning pretrained models.
        Higher values (1e-4) might cause divergence.
        Lower values (1e-6) will train slower but more stable.
        
    num_epochs : int
        Maximum number of training epochs. Training may stop earlier due to
        early stopping.
        
    patience : int
        Number of epochs to wait for improvement before early stopping.
        Higher values = more training time, potentially better results.
        Lower values = faster training, risk of stopping too early.
        
    max_length : int
        Maximum text sequence length in tokens. Longer sequences = more memory.
        80 is a good balance. Reduce to 64 or 40 if running out of memory.
        
    dropout_rate : float
        Probability of dropping neurons during training. Higher values = more
        regularization. Range: 0.1 to 0.5. Default 0.3 is quite aggressive.
        
    weight_decay : float
        L2 regularization strength. Higher = stronger regularization.
        Range: 0.01 to 0.1. Default 0.05 is moderate.
        
    warmup_steps : int
        Number of steps to linearly increase learning rate from 0 to target.
        Helps with training stability at the beginning.
        
    label_smoothing : float
        Smoothing factor for labels. 0.1 means labels become [0.1, 0.9] instead
        of [0, 1]. Prevents overconfidence. Set to 0 to disable.
        
    gradient_clip_value : float
        Maximum allowed gradient norm. Prevents exploding gradients.
        
    use_cosine_scheduler : bool
        If True, use cosine annealing schedule (smooth LR decay).
        If False, use ReduceLROnPlateau (reduce when validation plateaus).
        
    augmentation_prob : float
        Probability of applying augmentation to each training image.
        Higher = more regularization, slower training.
        
    validation_noise : bool
        If True, add small noise to images during validation.
        Tests model robustness.
        
    project_name : str
        Name of WandB project for logging
        
    run_name : str
        Name of this specific run. Auto-generated if None.
        
    Returns:
    --------
    tuple: (model, test_metrics)
        - model: Trained PyTorch model
        - test_metrics: Dictionary with test set metrics
        
    Example:
    --------
    >>> model, metrics = train_vilt_model(
    ...     train_df_path="data/train.csv",
    ...     val_df_path="data/val.csv", 
    ...     test_df_path="data/test.csv",
    ...     image_dir="data/images",
    ...     batch_size=8,
    ...     num_epochs=20
    ... )
    >>> print(f"Test accuracy: {metrics['accuracy']:.4f}")
    """
    
    # ===== STEP 1: Initialize Weights & Biases for experiment tracking =====
    # WandB logs metrics, hyperparameters, and allows comparing experiments
    wandb.init(
        project=project_name,  # Project groups related experiments
        name=run_name,         # Unique name for this run
        config={               # Log all hyperparameters
            "model_name": model_name,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "num_epochs": num_epochs,
            "patience": patience,
            "max_length": max_length,
            "dropout_rate": dropout_rate,
            "weight_decay": weight_decay,
            "warmup_steps": warmup_steps,
            "label_smoothing": label_smoothing,
            "gradient_clip_value": gradient_clip_value,
            "use_cosine_scheduler": use_cosine_scheduler,
            "augmentation_prob": augmentation_prob,
            "validation_noise": validation_noise
        }
    )
    
    # ===== STEP 2: Device setup =====
    # Use GPU if available, otherwise fall back to CPU
    # Training on GPU is ~10-50x faster than CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    if device.type == 'cuda':
        # Print GPU information
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # ===== STEP 3: Load data from CSV files =====
    print("Loading data...")
    train_df = pd.read_csv(train_df_path)  # Training set
    val_df = pd.read_csv(val_df_path)      # Validation set (for early stopping)
    test_df = pd.read_csv(test_df_path)    # Test set (final evaluation only)
    
    # Print dataset sizes
    print(f"Train size: {len(train_df)}")
    print(f"Validation size: {len(val_df)}")
    print(f"Test size: {len(test_df)}")
    
    # ===== STEP 4: Initialize ViLT processor =====
    # The processor handles both text tokenization and image preprocessing
    # It's loaded from the same pretrained model as the ViLT encoder
    processor = ViltProcessor.from_pretrained(model_name)
    
    # ===== STEP 5: Create PyTorch datasets =====
    # Training dataset: augmentation enabled
    train_dataset = ViLTDataset(
        train_df, image_dir, processor, max_length, 
        is_training=True,           # Enable training-specific behavior
        use_augmentation=True,      # Apply random augmentations
        augmentation_prob=augmentation_prob
    )
    
    # Validation dataset: no augmentation (we want consistent evaluation)
    val_dataset = ViLTDataset(
        val_df, image_dir, processor, max_length, 
        is_training=False,
        use_augmentation=False
    )
    
    # Test dataset: no augmentation
    test_dataset = ViLTDataset(
        test_df, image_dir, processor, max_length, 
        is_training=False,
        use_augmentation=False
    )
    
    # ===== STEP 6: Create DataLoaders =====
    # DataLoaders handle batching, shuffling, and parallel loading
    
    # Training loader: shuffle=True for random batch composition
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,           # Randomize sample order each epoch
        collate_fn=vilt_collate_fn,  # Custom function to batch samples
        num_workers=0,          # Set to 4+ for faster loading on multi-core CPU
        drop_last=True          # Drop incomplete last batch (helps with batch norm)
    )
    
    # Validation loader: shuffle=False for reproducible evaluation
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,          # Keep order consistent
        collate_fn=vilt_collate_fn,
        num_workers=0
    )
    
    # Test loader: shuffle=False
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        collate_fn=vilt_collate_fn,
        num_workers=0
    )
    
    # ===== STEP 7: Initialize the model =====
    print("Initializing model...")
    model = ViltWithGroundingFixed(
        model_name,           # Pretrained model to load
        num_labels=2,         # Binary classification (real/fake)
        dropout_rate=dropout_rate
    )
    
    # Move model to GPU/CPU
    model.to(device)
    
    # Log model size information
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # ===== STEP 8: Initialize optimizer =====
    # Use different learning rates for different parts of the model:
    # - Pretrained ViLT layers: lower LR (they're already trained)
    # - New classification head: higher LR (needs more learning)
    # This technique is called "discriminative fine-tuning"
    optimizer_params = [
        {
            'params': model.vilt.parameters(), 
            'lr': learning_rate * 0.1  # 10x smaller LR for pretrained layers
        },
        {
            'params': model.classifier.parameters(), 
            'lr': learning_rate        # Full LR for new classification head
        }
    ]
    
    # AdamW optimizer: Adam with proper weight decay (L2 regularization)
    # AdamW is the standard choice for transformer models
    optimizer = optim.AdamW(optimizer_params, weight_decay=weight_decay)
    
    # ===== STEP 9: Initialize learning rate scheduler =====
    # Scheduler adjusts learning rate during training
    total_steps = len(train_loader) * num_epochs  # Total training steps
    
    if use_cosine_scheduler:
        # Cosine annealing: smooth LR decay following cosine curve
        # Combined with warmup at the start
        
        # Warmup: linearly increase LR from 10% to 100% over warmup_steps
        warmup_scheduler = optim.lr_scheduler.LinearLR(
            optimizer, 
            start_factor=0.1,      # Start at 10% of target LR
            end_factor=1.0,        # End at 100% of target LR
            total_iters=warmup_steps
        )
        
        # Cosine annealing: smoothly decay LR after warmup
        cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=total_steps - warmup_steps,  # Steps after warmup
            eta_min=learning_rate * 0.01       # Final LR (1% of initial)
        )
        
        # Combine warmup and cosine schedulers
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer, 
            schedulers=[warmup_scheduler, cosine_scheduler], 
            milestones=[warmup_steps]  # Switch from warmup to cosine
        )
    else:
        # Alternative: ReduceLROnPlateau
        # Reduces LR when validation loss stops improving
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='min',        # Reduce when metric stops decreasing
            factor=0.5,        # Multiply LR by 0.5
            patience=3,        # Wait 3 epochs before reducing
            verbose=True       # Print when LR is reduced
        )
    
    # ===== STEP 10: Initialize loss function =====
    if label_smoothing > 0:
        # Label smoothing for regularization
        criterion = LabelSmoothing(num_classes=2, smoothing=label_smoothing)
    else:
        # Standard cross-entropy loss
        criterion = nn.CrossEntropyLoss()
    
    # ===== STEP 11: Initialize early stopping =====
    # Monitors validation loss and stops training when it stops improving
    early_stopping = EarlyStopping(
        patience=patience,     # Epochs to wait
        min_delta=0.001,       # Minimum improvement required
        monitor='val_loss',    # Metric to monitor
        mode='min'             # Stop when val_loss stops decreasing
    )
    
    # ===== STEP 12: Training loop =====
    print("Starting training...")
    print("=" * 60)
    
    # Track best model and metrics
    best_val_accuracy = 0
    train_losses = []      # History of training losses
    val_losses = []        # History of validation losses
    
    # Main training loop
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print("-" * 50)
        
        # ----- TRAINING PHASE -----
        # Set model to training mode:
        # - Enables dropout (neurons randomly dropped)
        # - Uses batch statistics for batch normalization
        model.train()
        
        total_train_loss = 0
        train_predictions = []
        train_labels = []
        
        # Progress bar for training batches
        train_pbar = tqdm(train_loader, desc=f"Training Epoch {epoch+1}")
        
        for batch_idx, batch in enumerate(train_pbar):
            # Move all tensors to the device (GPU/CPU)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            pixel_mask = batch['pixel_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Clear gradients from previous iteration
            # If not cleared, gradients accumulate (which is sometimes desired)
            optimizer.zero_grad()
            
            # Forward pass: compute predictions
            outputs = model(input_ids, attention_mask, pixel_values, pixel_mask)
            logits = outputs['logits']
            
            # Calculate loss
            loss = criterion(logits, labels)
            
            # Backward pass: compute gradients
            # PyTorch automatically computes gradients for all parameters
            loss.backward()
            
            # Gradient clipping: prevent exploding gradients
            # Scales gradients if their norm exceeds the threshold
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_value)
            
            # Update model weights using computed gradients
            optimizer.step()
            
            # Update learning rate (for cosine scheduler - updates per step)
            if use_cosine_scheduler:
                scheduler.step()
            
            # Accumulate metrics for epoch statistics
            total_train_loss += loss.item()
            train_predictions.extend(logits.detach().cpu().numpy())
            train_labels.extend(labels.cpu().numpy())
            
            # Update progress bar with current loss
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            # Log batch metrics to WandB every 50 batches
            if batch_idx % 50 == 0:
                wandb.log({
                    "batch_loss": loss.item(),
                    "learning_rate": optimizer.param_groups[0]['lr'],
                    "epoch": epoch,
                    "batch": batch_idx
                })
        
        # Calculate epoch-level training metrics
        avg_train_loss = total_train_loss / len(train_loader)
        train_metrics = compute_metrics(np.array(train_predictions), np.array(train_labels))
        train_losses.append(avg_train_loss)
        
        # ----- VALIDATION PHASE -----
        # Evaluate on validation set to check generalization
        print("Evaluating on validation set...")
        val_loss, val_metrics = evaluate_model(
            model, val_loader, criterion, device, 
            add_noise=validation_noise,  # Test robustness with noise
            noise_std=0.01
        )
        val_losses.append(val_loss)
        
        # Update scheduler if using ReduceLROnPlateau (updates per epoch)
        if not use_cosine_scheduler:
            scheduler.step(val_loss)
        
        # ----- PRINT EPOCH RESULTS -----
        print(f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_metrics['accuracy']:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
        
        # Calculate and print overfitting metric
        # Ratio > 1 indicates potential overfitting (val loss >> train loss)
        if len(train_losses) > 1 and len(val_losses) > 1:
            overfitting_ratio = val_loss / avg_train_loss
            print(f"Overfitting Ratio (Val/Train Loss): {overfitting_ratio:.3f}")
            # Healthy ratio is 1.0-1.5. Above 2.0 indicates significant overfitting.
        
        # ----- LOG TO WANDB -----
        wandb.log({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "train_accuracy": train_metrics['accuracy'],
            "train_f1": train_metrics['f1'],
            "val_loss": val_loss,
            "val_accuracy": val_metrics['accuracy'],
            "val_f1": val_metrics['f1'],
            "val_precision": val_metrics['precision'],
            "val_recall": val_metrics['recall'],
            "overfitting_ratio": val_loss / avg_train_loss if avg_train_loss > 0 else 1.0
        })
        
        # ----- SAVE BEST MODEL -----
        # Save checkpoint when validation accuracy improves
        if val_metrics['accuracy'] > best_val_accuracy:
            best_val_accuracy = val_metrics['accuracy']
            
            # Save model checkpoint with all necessary info to resume training
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_metrics['accuracy'],
                'val_loss': val_loss,
                'config': wandb.config
            }, 'best_vilt_model.pth')
            
            print(f"✓ New best model saved with validation accuracy: {val_metrics['accuracy']:.4f}")
        
        # ----- EARLY STOPPING CHECK -----
        # Stop training if validation loss hasn't improved for 'patience' epochs
        if early_stopping(val_loss, model):
            print(f"⚠ Early stopping triggered after {epoch+1} epochs")
            break
    
    # ===== STEP 13: Final test evaluation =====
    # Only done once after training is complete
    # This is our unbiased estimate of real-world performance
    print("\n" + "=" * 60)
    print("FINAL TEST EVALUATION")
    print("=" * 60)
    
    test_loss, test_metrics = evaluate_model(model, test_loader, criterion, device)
    
    # Print final results
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Test F1: {test_metrics['f1']:.4f}")
    print(f"Test Precision: {test_metrics['precision']:.4f}")
    print(f"Test Recall: {test_metrics['recall']:.4f}")
    
    # Log final test metrics to WandB
    wandb.log({
        "test_loss": test_loss,
        "test_accuracy": test_metrics['accuracy'],
        "test_f1": test_metrics['f1'],
        "test_precision": test_metrics['precision'],
        "test_recall": test_metrics['recall']
    })
    
    # ===== STEP 14: Save final model =====
    # Save the model at the end of training (may differ from best model)
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'test_metrics': test_metrics,
        'config': wandb.config
    }, 'final_vilt_model.pth')
    
    print("Models saved: 'best_vilt_model.pth' (best validation) and 'final_vilt_model.pth' (final)")
    
    # Close WandB run
    wandb.finish()
    
    return model, test_metrics


# ==================== ENSEMBLE TRAINING ====================
#
# Ensemble learning trains multiple models and combines their predictions.
# This often results in better performance than a single model because:
# - Different models make different errors
# - Averaging predictions reduces variance
# - More robust to overfitting
#
# This section provides:
# - train_ensemble_models: Train multiple models with different random seeds
# - evaluate_ensemble: Combine predictions from multiple models
# ============================================================

def train_ensemble_models(
    train_df_path,
    val_df_path,
    test_df_path,
    image_dir,
    n_models=3,
    base_config=None
):
    """
    Train an ensemble of models with different random seeds.
    
    Ensemble learning can improve accuracy by 1-3% over a single model.
    Each model in the ensemble is slightly different due to:
    - Different random seeds (affects weight initialization, shuffling)
    - Slightly varied hyperparameters (dropout, learning rate)
    
    Parameters:
    -----------
    train_df_path : str
        Path to training CSV
        
    val_df_path : str
        Path to validation CSV
        
    test_df_path : str
        Path to test CSV
        
    image_dir : str
        Directory containing images
        
    n_models : int
        Number of models in the ensemble (3-5 is typical)
        
    base_config : dict
        Base configuration for all models. If None, uses defaults.
        
    Returns:
    --------
    tuple: (ensemble_models, ensemble_results)
        - ensemble_models: List of trained models
        - ensemble_results: List of test metrics for each model
        
    Example:
    --------
    >>> models, results = train_ensemble_models(
    ...     "train.csv", "val.csv", "test.csv", "images/",
    ...     n_models=3
    ... )
    >>> # Then evaluate ensemble
    >>> ensemble_metrics = evaluate_ensemble(models, test_loader, device)
    """
    # Default configuration if none provided
    if base_config is None:
        base_config = {
            "model_name": "dandelin/vilt-b32-mlm",
            "batch_size": 8,
            "learning_rate": 1e-5,
            "num_epochs": 15,      # Fewer epochs per model for ensemble
            "patience": 8,
            "max_length": 80,
            "dropout_rate": 0.3,
            "weight_decay": 0.05,
            "warmup_steps": 100,
            "label_smoothing": 0.1,
            "project_name": "vilt-fake-news-ensemble"
        }
    
    # Store all models and their results
    ensemble_results = []
    ensemble_models = []
    
    # Train each model in the ensemble
    for i in range(n_models):
        print(f"\n{'='*60}")
        print(f"Training Ensemble Model {i+1}/{n_models}")
        print(f"{'='*60}")
        
        # Set different random seed for each model
        # This creates diversity in weight initialization and data shuffling
        torch.manual_seed(42 + i)
        np.random.seed(42 + i)
        random.seed(42 + i)
        
        # Create config with slight variations for diversity
        config = base_config.copy()
        config['run_name'] = f"ensemble_model_{i+1}"
        
        # Vary hyperparameters slightly (±5% for dropout, ±20% for LR)
        config['dropout_rate'] = base_config['dropout_rate'] + np.random.uniform(-0.05, 0.05)
        config['learning_rate'] = base_config['learning_rate'] * np.random.uniform(0.8, 1.2)
        config['augmentation_prob'] = 0.4 + np.random.uniform(0, 0.2)
        
        # Train this ensemble member
        model, test_metrics = train_vilt_model(
            train_df_path, val_df_path, test_df_path, image_dir, **config
        )
        
        # Store model and results
        ensemble_models.append(model)
        ensemble_results.append(test_metrics)
        
        # Save individual model checkpoint
        torch.save({
            'model_state_dict': model.state_dict(),
            'test_metrics': test_metrics,
            'config': config
        }, f'ensemble_model_{i+1}.pth')
    
    # Print ensemble summary
    print(f"\n{'='*60}")
    print("ENSEMBLE TRAINING SUMMARY")
    print(f"{'='*60}")
    
    # Calculate ensemble statistics
    accuracies = [result['accuracy'] for result in ensemble_results]
    f1_scores = [result['f1'] for result in ensemble_results]
    
    print(f"Individual Model Accuracies: {[f'{acc:.4f}' for acc in accuracies]}")
    print(f"Mean Accuracy: {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")
    print(f"Individual Model F1 Scores: {[f'{f1:.4f}' for f1 in f1_scores]}")
    print(f"Mean F1 Score: {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    
    return ensemble_models, ensemble_results


def evaluate_ensemble(ensemble_models, test_loader, device):
    """
    Evaluate an ensemble of models using probability averaging.
    
    For each sample, we:
    1. Get predictions from all models
    2. Average the probability distributions
    3. Take the class with highest average probability
    
    This "soft voting" approach often works better than hard voting
    (majority vote on predicted classes).
    
    Parameters:
    -----------
    ensemble_models : list
        List of trained PyTorch models
        
    test_loader : DataLoader
        DataLoader for test set
        
    device : torch.device
        Device to run inference on
        
    Returns:
    --------
    dict: Ensemble metrics (accuracy, precision, recall, F1)
        
    Example:
    --------
    >>> metrics = evaluate_ensemble(models, test_loader, device)
    >>> print(f"Ensemble Accuracy: {metrics['accuracy']:.4f}")
    """
    all_predictions = []
    all_labels = []
    
    # Set all models to evaluation mode
    for model in ensemble_models:
        model.eval()
    
    # Evaluate without computing gradients
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Ensemble Evaluation"):
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            pixel_mask = batch['pixel_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Collect predictions from all models
            batch_predictions = []
            for model in ensemble_models:
                outputs = model(input_ids, attention_mask, pixel_values, pixel_mask)
                logits = outputs['logits']
                # Convert logits to probabilities using softmax
                probs = F.softmax(logits, dim=1)
                batch_predictions.append(probs.cpu().numpy())
            
            # Average predictions across all models (soft voting)
            ensemble_probs = np.mean(batch_predictions, axis=0)
            
            # Store for metric calculation
            all_predictions.extend(ensemble_probs)
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate ensemble metrics
    ensemble_metrics = compute_metrics(np.array(all_predictions), np.array(all_labels))
    
    print(f"\nEnsemble Results:")
    print(f"  Accuracy: {ensemble_metrics['accuracy']:.4f}")
    print(f"  F1 Score: {ensemble_metrics['f1']:.4f}")
    
    return ensemble_metrics


# ==================== K-FOLD CROSS VALIDATION ====================
#
# K-Fold Cross Validation is a technique for robust model evaluation:
# - Dataset is split into K equal parts (folds)
# - Model is trained K times, each time using K-1 folds for training
#   and 1 fold for validation
# - Final performance is the average across all K folds
#
# Benefits:
# - More reliable performance estimate than single train/val split
# - Uses all data for both training and validation
# - Provides variance estimate (±std) for performance
#
# Note: K-Fold takes K times longer to train than single model!
# ============================================================

def k_fold_cross_validation(
    full_df_path,
    image_dir,
    k=5,
    base_config=None
):
    """
    Perform k-fold cross validation for robust model evaluation.
    
    K-Fold gives a more reliable estimate of model performance by
    training and evaluating on multiple train/val splits.
    
    How it works:
    1. Split data into K equal parts (folds)
    2. For each fold i:
       - Train on folds 1,2,...,i-1,i+1,...,K
       - Evaluate on fold i
    3. Report average and std of metrics across all folds
    
    Parameters:
    -----------
    full_df_path : str
        Path to CSV containing ALL data (will be split into folds)
        
    image_dir : str
        Directory containing images
        
    k : int
        Number of folds (5 or 10 is typical)
        
    base_config : dict
        Base configuration for training. If None, uses defaults.
        
    Returns:
    --------
    list: Metrics for each fold
    
    Example:
    --------
    >>> results = k_fold_cross_validation(
    ...     "data/full_dataset.csv",
    ...     "data/images",
    ...     k=5
    ... )
    >>> # Results: [{'accuracy': 0.85}, {'accuracy': 0.87}, ...]
    
    Note:
    -----
    This function uses the validation set as the test set for each fold.
    In a full pipeline, you might want a held-out test set separate from
    all folds.
    """
    # Import StratifiedKFold for balanced splits
    from sklearn.model_selection import StratifiedKFold
    
    # Default configuration if none provided
    if base_config is None:
        base_config = {
            "model_name": "dandelin/vilt-b32-mlm",
            "batch_size": 8,
            "learning_rate": 1e-5,
            "num_epochs": 10,      # Fewer epochs for k-fold (faster)
            "patience": 5,
            "max_length": 80,
            "dropout_rate": 0.3,
            "weight_decay": 0.05,
            "project_name": "vilt-fake-news-kfold"
        }
    
    # Load the full dataset
    full_df = pd.read_csv(full_df_path)
    print(f"Loaded {len(full_df)} samples for {k}-fold cross validation")
    
    # Create stratified k-fold splitter
    # Stratified = maintains class distribution in each fold
    skf = StratifiedKFold(
        n_splits=k,           # Number of folds
        shuffle=True,         # Shuffle before splitting
        random_state=42       # For reproducibility
    )
    
    # Store results from each fold
    fold_results = []
    
    # Iterate through each fold
    # split() returns indices for train and validation sets
    for fold, (train_idx, val_idx) in enumerate(skf.split(full_df, full_df['label'])):
        print(f"\n{'='*60}")
        print(f"K-Fold Cross Validation - Fold {fold+1}/{k}")
        print(f"{'='*60}")
        print(f"Train samples: {len(train_idx)}, Validation samples: {len(val_idx)}")
        
        # Split data for this fold
        train_fold_df = full_df.iloc[train_idx].reset_index(drop=True)
        val_fold_df = full_df.iloc[val_idx].reset_index(drop=True)
        
        # Save to temporary CSV files (train_vilt_model expects file paths)
        train_fold_path = f'temp_train_fold_{fold}.csv'
        val_fold_path = f'temp_val_fold_{fold}.csv'
        
        train_fold_df.to_csv(train_fold_path, index=False)
        val_fold_df.to_csv(val_fold_path, index=False)
        
        # Create config for this fold
        fold_config = base_config.copy()
        fold_config['run_name'] = f"kfold_fold_{fold+1}"
        
        try:
            # Train model for this fold
            # Note: val_fold_path is used as both val and test set
            model, fold_metrics = train_vilt_model(
                train_fold_path,   # Training data
                val_fold_path,     # Validation data
                val_fold_path,     # Test data (same as val for k-fold)
                image_dir, 
                **fold_config
            )
            
            fold_results.append(fold_metrics)
            
            # Save fold model checkpoint
            torch.save({
                'model_state_dict': model.state_dict(),
                'fold_metrics': fold_metrics,
                'fold': fold
            }, f'kfold_model_fold_{fold+1}.pth')
            
        except Exception as e:
            print(f"Error in fold {fold+1}: {e}")
            continue  # Skip this fold but continue with others
        
        finally:
            # Clean up temporary CSV files
            if os.path.exists(train_fold_path):
                os.remove(train_fold_path)
            if os.path.exists(val_fold_path):
                os.remove(val_fold_path)
    
    # Calculate and print cross-validation statistics
    if fold_results:
        accuracies = [result['accuracy'] for result in fold_results]
        f1_scores = [result['f1'] for result in fold_results]
        
        print(f"\n{'='*60}")
        print("K-FOLD CROSS VALIDATION RESULTS")
        print(f"{'='*60}")
        print(f"Fold Accuracies: {[f'{acc:.4f}' for acc in accuracies]}")
        print(f"Mean CV Accuracy: {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")
        print(f"Fold F1 Scores: {[f'{f1:.4f}' for f1 in f1_scores]}")
        print(f"Mean CV F1 Score: {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
        
        # Interpretation guide
        print("\nInterpretation:")
        print("- Low std (±0.01-0.02): Model is stable, results are reliable")
        print("- High std (±0.05+): Model is sensitive to data split, may need more data")
        
        return fold_results
    else:
        print("No successful folds completed!")
        return []


# ==================== USAGE EXAMPLE / MAIN SCRIPT ====================
#
# This section runs when you execute the script directly:
#   python train.py
#
# To use this script:
# 1. Update the paths in the 'config' dictionary below
# 2. Make sure your data is in the expected format (see top of file)
# 3. Run: python train.py
#
# You can also import and call the functions from another script:
#   from train import train_vilt_model
#   model, metrics = train_vilt_model(...)
# ============================================================

if __name__ == "__main__":
    # ===== CONFIGURATION =====
    # Update these paths to point to your data files!
    
    config = {
        # ----- DATA PATHS (MUST UPDATE THESE!) -----
        "train_df_path": "data/Preprocessed/train.csv",  # Training CSV
        "val_df_path": "data/Preprocessed/val.csv",      # Validation CSV
        "test_df_path": "data/Preprocessed/test.csv",    # Test CSV
        "image_dir": "data/images",                       # Folder containing images
        
        # ----- MODEL SETTINGS -----
        "model_name": "dandelin/vilt-b32-mlm",  # Don't change unless using different model
        
        # ----- TRAINING HYPERPARAMETERS -----
        # Adjust these based on your GPU memory and dataset size
        "batch_size": 8,           # Reduce to 4 or 2 if GPU runs out of memory
        "learning_rate": 1e-5,     # Good default for fine-tuning (don't go above 1e-4)
        "num_epochs": 20,          # Maximum epochs (will stop early if not improving)
        "patience": 10,            # Early stopping patience
        "max_length": 80,          # Max text length (reduce to 64 if memory issues)
        
        # ----- REGULARIZATION (prevent overfitting) -----
        "dropout_rate": 0.3,       # 30% dropout (0.2-0.4 is good range)
        "weight_decay": 0.05,      # L2 regularization (0.01-0.1 is good range)
        "label_smoothing": 0.1,    # Makes model less overconfident
        "augmentation_prob": 0.5,  # 50% chance of augmenting each image
        "validation_noise": True,  # Add noise during validation for robustness
        
        # ----- LEARNING RATE SCHEDULE -----
        "warmup_steps": 100,       # Gradual LR increase at start
        "gradient_clip_value": 1.0,# Prevent exploding gradients
        "use_cosine_scheduler": True,  # Smooth LR decay
        
        # ----- WANDB LOGGING -----
        "project_name": "vilt-fake-news-detection-enhanced",  # WandB project
        "run_name": "vilt-overfitting-prevention-v1"          # This run's name
    }
    
    # Print configuration summary
    print("=" * 70)
    print("🚀 ViLT FAKE NEWS DETECTION TRAINING")
    print("=" * 70)
    print("\nConfiguration:")
    print(f"  Data Paths:")
    print(f"    - Train: {config['train_df_path']}")
    print(f"    - Val:   {config['val_df_path']}")
    print(f"    - Test:  {config['test_df_path']}")
    print(f"    - Images: {config['image_dir']}")
    print(f"\n  Training Settings:")
    print(f"    - Batch Size: {config['batch_size']}")
    print(f"    - Learning Rate: {config['learning_rate']}")
    print(f"    - Max Epochs: {config['num_epochs']}")
    print(f"    - Early Stopping Patience: {config['patience']}")
    print(f"\n  Regularization:")
    print(f"    - Dropout: {config['dropout_rate']}")
    print(f"    - Weight Decay: {config['weight_decay']}")
    print(f"    - Label Smoothing: {config['label_smoothing']}")
    print("=" * 70)
    
    # ===== TRAIN SINGLE MODEL =====
    try:
        print("\n📖 STEP 1: Training Single Model")
        print("-" * 40)
        
        model, test_metrics = train_vilt_model(**config)
        
        print("\n✅ Single model training completed!")
        print(f"   Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"   Test F1 Score: {test_metrics['f1']:.4f}")
        
        # ===== OPTIONAL: TRAIN ENSEMBLE =====
        # Uncomment the following section to train an ensemble
        # (trains 3 models, takes ~3x longer but can improve accuracy 1-3%)
        
        print("\n" + "=" * 70)
        print("📖 STEP 2: Training Ensemble (Optional)")
        print("-" * 40)
        
        ensemble_config = config.copy()
        ensemble_config['num_epochs'] = 15  # Fewer epochs per model
        ensemble_config['patience'] = 8
        
        ensemble_models, ensemble_results = train_ensemble_models(
            config['train_df_path'],
            config['val_df_path'],
            config['test_df_path'],
            config['image_dir'],
            n_models=3,            # Number of models in ensemble
            base_config=ensemble_config
        )
        
        print("\n✅ Ensemble training completed!")
        
        # ===== OPTIONAL: K-FOLD CROSS VALIDATION =====
        # Uncomment the following section for k-fold cross validation
        # (more robust evaluation, takes ~5x longer for k=5)
        
        """
        print("\n" + "=" * 70)
        print("📖 STEP 3: K-Fold Cross Validation (Optional)")
        print("-" * 40)
        
        kfold_config = config.copy()
        kfold_config['num_epochs'] = 8  # Fewer epochs for faster k-fold
        kfold_config['patience'] = 4
        
        # Note: K-fold needs a single CSV with ALL data (not split)
        cv_results = k_fold_cross_validation(
            "data/Preprocessed/full_dataset.csv",  # CSV with all data
            config['image_dir'],
            k=5,  # 5-fold cross validation
            base_config=kfold_config
        )
        
        print("\n✅ K-Fold Cross Validation completed!")
        """
        
    except FileNotFoundError as e:
        print(f"\n❌ File not found: {e}")
        print("\nPlease check that your data paths are correct:")
        print(f"  - train_df_path: {config['train_df_path']}")
        print(f"  - val_df_path: {config['val_df_path']}")
        print(f"  - test_df_path: {config['test_df_path']}")
        print(f"  - image_dir: {config['image_dir']}")
        
    except RuntimeError as e:
        if "CUDA out of memory" in str(e):
            print(f"\n❌ GPU out of memory!")
            print("\nTry reducing:")
            print("  - batch_size (try 4 or 2)")
            print("  - max_length (try 64 or 40)")
        else:
            print(f"\n❌ Runtime error: {e}")
            import traceback
            traceback.print_exc()
            
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Final summary
    print("\n" + "=" * 70)
    print("✅ TRAINING COMPLETE!")
    print("=" * 70)
    print("\nSaved models:")
    print("  - best_vilt_model.pth (best validation accuracy)")
    print("  - final_vilt_model.pth (final epoch)")
    print("  - ensemble_model_*.pth (if ensemble was trained)")
    print("\nTo use a trained model for inference:")
    print("""
    from train import ViltWithGroundingFixed
    from transformers import ViltProcessor
    import torch
    
    # Load model
    model = ViltWithGroundingFixed()
    checkpoint = torch.load('best_vilt_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load processor
    processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-mlm")
    
    # Prepare input
    from PIL import Image
    image = Image.open("test_image.jpg")
    text = "Your news headline and text here"
    encoding = processor(image, text, return_tensors="pt")
    
    # Predict
    with torch.no_grad():
        outputs = model(encoding['input_ids'], encoding['attention_mask'], 
                       encoding['pixel_values'], encoding['pixel_mask'])
        prediction = outputs['logits'].argmax(dim=1).item()
        
    print("Fake" if prediction == 1 else "Real")
    """)