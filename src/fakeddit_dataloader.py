# Fakeddit Dataset Loader for Multimodal Fake News Detection
# Dataset: https://fakeddit.netlify.app/
# GitHub: https://github.com/entitize/Fakeddit

import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from transformers import ViltProcessor
import requests
from io import BytesIO
from tqdm import tqdm


class FakedditDataset(Dataset):
    """
    Dataset class for Fakeddit multimodal fake news detection.
    
    Fakeddit columns:
    - clean_title: cleaned text title
    - 2_way_label: binary (0=real, 1=fake)
    - 3_way_label: (0=true, 1=satire/parody, 2=fake)
    - 6_way_label: fine-grained categories (0-5)
    - id: post ID (used for image filename)
    
    Label meanings for 6_way_label:
        0: True
        1: Satire/Parody
        2: Misleading Content
        3: Imposter Content
        4: False Connection
        5: Manipulated Content
    """
    
    def __init__(self, tsv_path, image_dir, processor, label_type='2_way_label', 
                 max_length=40, filter_missing_images=True):
        """
        Args:
            tsv_path: Path to the TSV file (train.tsv, validate.tsv, test.tsv)
            image_dir: Directory containing downloaded images
            processor: ViltProcessor instance
            label_type: '2_way_label', '3_way_label', or '6_way_label'
            max_length: Max sequence length for text
            filter_missing_images: Whether to filter out samples without images
        """
        self.df = pd.read_csv(tsv_path, sep='\t')
        self.image_dir = image_dir
        self.processor = processor
        self.label_type = label_type
        self.max_length = max_length
        
        # Validate label type
        valid_labels = ['2_way_label', '3_way_label', '6_way_label']
        if label_type not in valid_labels:
            raise ValueError(f"label_type must be one of {valid_labels}")
        
        # Filter to only include samples with existing images
        if filter_missing_images:
            self.df = self._filter_existing_images()
        
        # Reset index after filtering
        self.df = self.df.reset_index(drop=True)
        
        # Get number of classes
        self.num_classes = self._get_num_classes()
        
        print(f"Loaded {len(self.df)} samples from {os.path.basename(tsv_path)}")
        print(f"Using label type: {label_type} ({self.num_classes} classes)")
        print(f"Label distribution:\n{self.df[label_type].value_counts().sort_index()}")
    
    def _get_num_classes(self):
        """Get number of classes based on label type"""
        if self.label_type == '2_way_label':
            return 2
        elif self.label_type == '3_way_label':
            return 3
        elif self.label_type == '6_way_label':
            return 6
        return len(self.df[self.label_type].unique())
    
    def _filter_existing_images(self):
        """Filter dataset to only include samples where image exists"""
        valid_indices = []
        
        print("Checking for existing images...")
        for idx in tqdm(range(len(self.df)), desc="Filtering"):
            row = self.df.iloc[idx]
            image_path = self._get_image_path(row['id'])
            if os.path.exists(image_path):
                valid_indices.append(idx)
        
        filtered_df = self.df.iloc[valid_indices]
        print(f"Filtered: {len(self.df)} -> {len(filtered_df)} samples with existing images")
        return filtered_df
    
    def _get_image_path(self, post_id):
        """Construct image path from post ID"""
        # Fakeddit images are typically saved as {id}.jpg
        extensions = ['.jpg', '.png', '.jpeg', '.gif', '.webp']
        
        for ext in extensions:
            path = os.path.join(self.image_dir, f"{post_id}{ext}")
            if os.path.exists(path):
                return path
        
        # Default to .jpg if no existing file found
        return os.path.join(self.image_dir, f"{post_id}.jpg")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Get text (clean_title is the main text column in Fakeddit)
        text = str(row['clean_title']) if pd.notna(row.get('clean_title')) else ""
        if not text.strip():
            text = "No title available"
        
        # Get image
        image_path = self._get_image_path(row['id'])
        try:
            if os.path.exists(image_path):
                image = Image.open(image_path).convert('RGB')
                image = image.resize((384, 384), Image.Resampling.LANCZOS)
            else:
                # Use placeholder if image doesn't exist
                image = Image.new('RGB', (384, 384), color='white')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            image = Image.new('RGB', (384, 384), color='white')
        
        # Get label
        label = int(row[self.label_type])
        
        # Process with ViLT processor
        try:
            encoding = self.processor(
                images=image,
                text=text,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            
            # Remove batch dimension
            for key in encoding:
                if encoding[key].dim() > 1:
                    encoding[key] = encoding[key].squeeze(0)
            
            encoding['labels'] = torch.tensor(label, dtype=torch.long)
            return encoding
            
        except Exception as e:
            print(f"Error processing item {idx}: {e}")
            return {
                'input_ids': torch.zeros(self.max_length, dtype=torch.long),
                'attention_mask': torch.zeros(self.max_length, dtype=torch.long),
                'token_type_ids': torch.zeros(self.max_length, dtype=torch.long),
                'pixel_values': torch.zeros(3, 384, 384, dtype=torch.float),
                'pixel_mask': torch.ones(384, 384, dtype=torch.long),
                'labels': torch.tensor(label, dtype=torch.long)
            }
    
    def get_info(self):
        """Return dataset information"""
        return {
            'num_samples': len(self.df),
            'num_classes': self.num_classes,
            'label_type': self.label_type,
            'columns': list(self.df.columns),
            'label_distribution': self.df[self.label_type].value_counts().to_dict()
        }


def download_fakeddit_images(tsv_path, output_dir, max_samples=None):
    """
    Download images for Fakeddit dataset.
    
    Args:
        tsv_path: Path to the TSV file containing image URLs
        output_dir: Directory to save downloaded images
        max_samples: Maximum number of samples to download (None for all)
    """
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(tsv_path, sep='\t')
    
    if max_samples:
        df = df.head(max_samples)
    
    downloaded = 0
    skipped = 0
    failed = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Downloading images"):
        post_id = row['id']
        image_url = row.get('image_url', None)
        
        if image_url is None or pd.isna(image_url):
            skipped += 1
            continue
        
        output_path = os.path.join(output_dir, f"{post_id}.jpg")
        
        # Skip if already downloaded
        if os.path.exists(output_path):
            skipped += 1
            continue
        
        try:
            response = requests.get(image_url, timeout=15)
            if response.status_code == 200:
                img = Image.open(BytesIO(response.content))
                img = img.convert('RGB')
                img.save(output_path, 'JPEG', quality=85)
                downloaded += 1
            else:
                failed += 1
        except Exception as e:
            failed += 1
    
    print(f"\nDownload complete!")
    print(f"  Downloaded: {downloaded}")
    print(f"  Skipped (already exists or no URL): {skipped}")
    print(f"  Failed: {failed}")


def create_fakeddit_dataloaders(data_dir, image_dir, processor, 
                                 label_type='2_way_label', 
                                 batch_size=8, 
                                 max_length=40,
                                 num_workers=0):
    """
    Convenience function to create train/val/test dataloaders for Fakeddit.
    
    Args:
        data_dir: Directory containing train.tsv, validate.tsv, test.tsv
        image_dir: Directory containing downloaded images
        processor: ViltProcessor instance
        label_type: '2_way_label', '3_way_label', or '6_way_label'
        batch_size: Batch size for dataloaders
        max_length: Max sequence length for text
        num_workers: Number of workers for dataloaders
    
    Returns:
        tuple: (train_loader, val_loader, test_loader, num_classes)
    """
    # Create datasets
    train_dataset = FakedditDataset(
        tsv_path=os.path.join(data_dir, "train.tsv"),
        image_dir=image_dir,
        processor=processor,
        label_type=label_type,
        max_length=max_length
    )
    
    val_dataset = FakedditDataset(
        tsv_path=os.path.join(data_dir, "validate.tsv"),
        image_dir=image_dir,
        processor=processor,
        label_type=label_type,
        max_length=max_length
    )
    
    test_dataset = FakedditDataset(
        tsv_path=os.path.join(data_dir, "test.tsv"),
        image_dir=image_dir,
        processor=processor,
        label_type=label_type,
        max_length=max_length
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    num_classes = train_dataset.num_classes
    
    print(f"\n{'='*50}")
    print(f"Fakeddit DataLoaders Created")
    print(f"{'='*50}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Num classes: {num_classes}")
    print(f"Batch size: {batch_size}")
    print(f"{'='*50}\n")
    
    return train_loader, val_loader, test_loader, num_classes


# === USAGE EXAMPLE ===
if __name__ == "__main__":
    from transformers import ViltProcessor
    
    # ===========================================
    # STEP 1: Set your paths here
    # ===========================================
    FAKEDDIT_DATA_DIR = r"D:\ahmed\Fake_News_Detection\data\fakeddit"  # Contains train.tsv, validate.tsv, test.tsv
    IMAGE_DIR = r"D:\ahmed\Fake_News_Detection\Images\fakeddit_images"  # Where images will be/are stored
    
    # ===========================================
    # STEP 2: Download images (run once)
    # ===========================================
    # Uncomment to download images:
    # download_fakeddit_images(
    #     tsv_path=os.path.join(FAKEDDIT_DATA_DIR, "train.tsv"),
    #     output_dir=IMAGE_DIR,
    #     max_samples=10000  # Start with a subset, remove for full dataset
    # )
    
    # ===========================================
    # STEP 3: Create dataloaders
    # ===========================================
    processor = ViltProcessor.from_pretrained("dandelin/vilt-b32-mlm")
    
    # Option A: Use convenience function
    train_loader, val_loader, test_loader, num_classes = create_fakeddit_dataloaders(
        data_dir=FAKEDDIT_DATA_DIR,
        image_dir=IMAGE_DIR,
        processor=processor,
        label_type='6_way_label',  # Use '6_way_label' for the Fakeddit challenge
        batch_size=8,
        max_length=40
    )
    
    # Option B: Create datasets manually
    # train_dataset = FakedditDataset(
    #     tsv_path=os.path.join(FAKEDDIT_DATA_DIR, "train.tsv"),
    #     image_dir=IMAGE_DIR,
    #     processor=processor,
    #     label_type='6_way_label',
    #     max_length=40
    # )
    # train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    
    # ===========================================
    # STEP 4: Test the dataloader
    # ===========================================
    print("\nTesting dataloader...")
    batch = next(iter(train_loader))
    print(f"Batch keys: {batch.keys()}")
    print(f"Input IDs shape: {batch['input_ids'].shape}")
    print(f"Pixel values shape: {batch['pixel_values'].shape}")
    print(f"Labels shape: {batch['labels'].shape}")
    print(f"Labels: {batch['labels']}")
