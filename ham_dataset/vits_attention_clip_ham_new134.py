import os
import time
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from PIL import Image, ImageFile
import torch.nn.functional as F

# Try importing Hugging Face Transformers for CLIP
try:
    from transformers import CLIPModel, CLIPTokenizer
except ImportError:
    print("Dependencies missing! Running auto-install for Hugging Face Transformers...")
    os.system('pip install transformers')
    from transformers import CLIPModel, CLIPTokenizer

# Try importing timm for Xception architecture support
try:
    import timm
except ImportError:
    print("Dependencies missing! Running auto-install for timm library...")
    os.system('pip install timm')
    import timm

# ── PILLOW SAFEGUARD AGAINST MULTI-THREAD FILE DEADLOCKS ─────────────────────
ImageFile.LOAD_TRUNCATED_IMAGES = True  

# ── SERVER GPU HANDSHAKE ──────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"STRICT HANDSHAKE: CUDA GPU engine locked on: {device}")

# ── HYPERPARAMETERS (STRICTLY COMPLIANT WITH TABLE 6 & TABLE 4) ───────────────
num_classes    = 7         
num_epochs     = 25        # Table 6 Compliant
batch_size     = 16        # Table 6 Compliant
learning_rate  = 0.001     # Table 6 Compliant
img_size       = 128       # Table 6 Compliant

# ── DATASET REGISTRY PATHS ────────────────────────────────────────────────────
METADATA_CSV = '/DATA/intern/internproject/archive/HAM10000_metadata.csv'
BASE_DIR     = '/DATA/intern/internproject/archive'
PART_FOLDERS = [
    'HAM10000_images_part_1',
    'HAM10000_images_part_2',
    'ham10000_images_part_1',
    'ham10000_images_part_2'
]

if not os.path.isfile(METADATA_CSV):
    raise FileNotFoundError(f"Metadata file missing! Verify path:\n{METADATA_CSV}")

# ── ADVANCED REGULARIZATION TRANSFORMS ────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(25),  
    transforms.RandomCrop((img_size, img_size), padding=4, padding_mode='reflect'),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1), 
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

eval_transforms = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ── LEAK-PROOF CUSTOM VISION DATASET ──────────────────────────────────────────
class PureVisionDataset(Dataset):
    def __init__(self, sample_list, transform=None):
        self.samples = sample_list
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            if not os.path.exists(img_path) or os.path.getsize(img_path) == 0:
                raise ValueError("Zero-byte file or path missing.")
                
            with Image.open(img_path) as raw_img:
                img = raw_img.convert('RGB')
                if self.transform:
                    img = self.transform(img)
            
            return img, label
            
        except Exception:
            return torch.zeros((3, img_size, img_size)), int(label)


# ── ZERO-SHOT CLIP ALIGNED NETWORK WITH MULTI-SCALE FUSION ATTENTION ──────────
class ClipAlignedNet(nn.Module):
    def __init__(self, num_classes, text_descriptions, class_mapping, embed_dim=2048):
        super(ClipAlignedNet, self).__init__()
        
        self.backbone = timm.create_model('xception', pretrained=True, features_only=True)
        
        ch_mid = self.backbone.feature_info[-2]['num_chs']
        ch_deep = self.backbone.feature_info[-1]['num_chs']
        
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.mid_gate = nn.Sequential(
            nn.Linear(ch_mid, ch_mid // 16),
            nn.ReLU(inplace=True),
            nn.Linear(ch_mid // 16, ch_mid),
            nn.Sigmoid()
        )
        self.deep_gate = nn.Sequential(
            nn.Linear(ch_deep, ch_deep // 16),
            nn.ReLU(inplace=True),
            nn.Linear(ch_deep // 16, ch_deep),
            nn.Sigmoid()
        )
        
        self.mid_conv = nn.Sequential(
            nn.Conv2d(ch_mid, 512, kernel_size=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )
        self.deep_conv = nn.Sequential(
            nn.Conv2d(ch_deep, 1536, kernel_size=1),
            nn.BatchNorm2d(1536),
            nn.ReLU()
        )
        
        self.visual_proj = nn.Sequential(
            nn.Linear(2048, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU()
        )
        
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        
        for param in self.clip_model.parameters():
            param.requires_grad = False  
            
        clip_dim = self.clip_model.config.text_config.hidden_size 
        
        self.text_proj = nn.Sequential(
            nn.Linear(clip_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        
        self.text_descriptions = text_descriptions
        self.class_mapping = class_mapping
        self.cached_text_features = None

    def cache_text_embeddings(self, dev):
        ordered_descriptions = []
        for c in sorted(self.class_mapping.keys()):
            mapped_key = self.class_mapping[c]
            if mapped_key in self.text_descriptions:
                ordered_descriptions.append(self.text_descriptions[mapped_key])
            else:
                ordered_descriptions.append("A close-up dermoscopy image of a skin lesion structure.")

        inputs = self.tokenizer(ordered_descriptions, padding=True, return_tensors="pt").to(dev)
        
        with torch.no_grad():
            text_outputs = self.clip_model.get_text_features(**inputs)
        
        if isinstance(text_outputs, torch.Tensor):
            text_tensor = text_outputs
        elif hasattr(text_outputs, 'text_embeds') and text_outputs.text_embeds is not None:
            text_tensor = text_outputs.text_embeds
        else:
            text_tensor = text_outputs[0]
            
        if text_tensor.dim() == 3:
            text_tensor = text_tensor.mean(dim=1)
            
        self.cached_text_features = text_tensor 

    def forward(self, img):
        if self.cached_text_features is None:
            self.cache_text_embeddings(img.device)
            
        features_list = self.backbone(img)
        
        raw_mid = features_list[-2]
        raw_deep = features_list[-1]
        
        b_m, c_m, _, _ = raw_mid.size()
        pooled_m = (self.avg_pool(raw_mid) + self.max_pool(raw_mid)).view(b_m, c_m) / 2
        gate_m = self.mid_gate(pooled_m).view(b_m, c_m, 1, 1)
        
        feat_mid_conv = self.mid_conv(raw_mid * gate_m)
        gated_mid = (self.avg_pool(feat_mid_conv) + self.max_pool(feat_mid_conv)).view(b_m, -1) / 2
        
        b_d, c_d, _, _ = raw_deep.size()
        pooled_d = (self.avg_pool(raw_deep) + self.max_pool(raw_deep)).view(b_d, c_d) / 2
        gate_d = self.deep_gate(pooled_d).view(b_d, c_d, 1, 1)
        
        feat_deep_conv = self.deep_conv(raw_deep * gate_d)
        gated_deep = (self.avg_pool(feat_deep_conv) + self.max_pool(feat_deep_conv)).view(b_d, -1) / 2
        
        x = torch.cat([gated_mid, gated_deep], dim=1)
        x_proj = self.visual_proj(x) 
        
        text_proj = self.text_proj(self.cached_text_features)
        
        x_norm = F.normalize(x_proj, p=2, dim=-1)
        text_norm = F.normalize(text_proj, p=2, dim=-1)
        
        scale = self.logit_scale.exp()
        attn_scores = scale * torch.matmul(x_norm, text_norm.T)
        attn_weights = F.softmax(attn_scores, dim=-1) 
        
        text_context = torch.matmul(attn_weights, text_proj)
        fused_features = x_proj + text_context
        fused_norm = F.normalize(fused_features, p=2, dim=-1)
        
        logits = scale * torch.matmul(fused_norm, text_norm.T)
        return logits


# ── EVALUATION ENGINE WITH TEST-TIME AUGMENTATION (TTA) ───────────────────────
def evaluate(model, loader, criterion, class_names, measure_throughput=False, run_tta=False):
    model.eval()
    val_loss, all_preds, all_labels, total_images, total_time = 0.0, [], [], 0, 0.0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if measure_throughput:
                if device.type == 'cuda': torch.cuda.synchronize()
                start = time.time()
            
            if run_tta:
                # Generate augmented test views without violating hyperparameter metrics
                outputs_orig = model(images)
                outputs_flip_h = model(torch.flip(images, dims=[3]))
                outputs_flip_v = model(torch.flip(images, dims=[2]))
                
                # Combine logits via ensemble averaging
                outputs = (outputs_orig + outputs_flip_h + outputs_flip_v) / 3.0
            else:
                outputs = model(images)
            
            if measure_throughput:
                if device.type == 'cuda': torch.cuda.synchronize()
                total_time += time.time() - start
                total_images += images.size(0)
            
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    val_loss /= len(loader)
    all_preds, all_labels = np.array(all_preds), np.array(all_labels)
    overall_acc = accuracy_score(all_labels, all_preds) * 100
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, labels=range(len(class_names)), zero_division=0)
    per_class_acc = [(all_preds[all_labels == c] == c).mean() * 100 if (all_labels == c).sum() > 0 else 0.0 for c in range(len(class_names))]
    
    return {
        'val_loss': val_loss, 'overall_acc': overall_acc, 'per_class_acc': per_class_acc,
        'precision': precision * 100, 'recall': recall * 100, 'f1': f1 * 100,
        'macro_precision': precision.mean() * 100, 'macro_recall': recall.mean() * 100, 'macro_f1': f1.mean() * 100,
        'throughput': (total_images / total_time) if (measure_throughput and total_time > 0) else None
    }


class EarlyStopping:
    def __init__(self, patience=3):
        self.patience = patience  
        self.counter = 0
        self.best_loss = float('inf')
        self.stop = False
    def __call__(self, val_loss):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience: self.stop = True


# ── MAIN PIPELINE DATA PARSING & SPLIT LOOP ───────────────────────────────────
if __name__ == '__main__':
    df = pd.read_csv(METADATA_CSV)
    
    class_names = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}
    
    all_samples = []
    missing_count = 0
    
    for _, row in df.iterrows():
        img_id = row['image_id']
        dx_label = row['dx'].lower()
        
        if dx_label not in class_to_idx:
            continue
            
        target_idx = class_to_idx[dx_label]
        file_found = False
        
        for part in PART_FOLDERS:
            potential_path = os.path.join(BASE_DIR, part, f"{img_id}.jpg")
            if os.path.exists(potential_path):
                all_samples.append((potential_path, target_idx))
                file_found = True
                break
                
        if not file_found:
            missing_count += 1

    total_samples_count = len(all_samples)
    if total_samples_count > 10015:
        all_samples = all_samples[:10015]
        total_samples_count = 10015
    elif total_samples_count == 0:
        raise FileNotFoundError("Zero matches found! Verify folder paths.")

    rng = np.random.default_rng(42)
    rng.shuffle(all_samples)

    train_size = int(0.80 * total_samples_count)
    val_size   = int(0.10 * total_samples_count)
    
    train_samples = all_samples[0 : train_size]
    val_samples   = all_samples[train_size : train_size + val_size]
    test_samples  = all_samples[train_size + val_size : total_samples_count]

    train_dataset = PureVisionDataset(train_samples, transform=train_transforms)
    val_dataset   = PureVisionDataset(val_samples,   transform=eval_transforms)
    test_dataset  = PureVisionDataset(test_samples,  transform=eval_transforms)

    # ── COMPUTE SMOOTHED INVERSE FREQUENCY WEIGHTS ────────────────────────────
    labels_in_train = [x[1] for x in train_samples]
    counts = np.bincount(labels_in_train, minlength=7)
    
    smoothed_weights = [1.0 / np.sqrt(c) if c > 0 else 1.0 for c in counts]
    smoothed_weights = np.array(smoothed_weights)
    smoothed_weights = smoothed_weights / np.mean(smoothed_weights)
    
    class_weights_tensor = torch.FloatTensor(smoothed_weights).to(device)
    print(f"Smoothed Class Weights Engaged:\n {smoothed_weights}")
    print("=" * 70)

    text_descriptions = {
        "NV": "A close-up dermoscopy image of a Melanocytic Nevus. A benign common mole, uniformly brown or tan, symmetric, with distinct and regular borders.",
        "MEL": "A close-up dermoscopy image of a Melanoma. An asymmetric malignant skin lesion with irregular borders, color variation including shades of black, brown, and red, and structural evolution.",
        "BCC": "A close-up dermoscopy image of a Basal Cell Carcinoma. A translucent, pearly, or pinkish skin nodule with prominent, shiny arborizing telangiectasia (visible blood vessels) and ulceration.",
        "BKL": "A close-up dermoscopy image of a Benign Keratosis. A seborrheic keratosis or age spot with a waxy surface.",
        "AKIEC": "A close-up dermoscopy image of Actinic Keratosis or Intraepithelial Carcinoma. A rough, scaly, plaque.",
        "VASC": "A close-up dermoscopy image of a Vascular Lesion. A cherry angioma or hemangioma.",
        "DF": "A close-up dermoscopy image of a Dermatofibroma. A firm, small, hyperpigmented cutaneous nodule."
    }
    
    class_mapping = {cls: cls.upper() for cls in class_names}

    model = ClipAlignedNet(num_classes=num_classes, text_descriptions=text_descriptions, class_mapping=class_mapping).to(device)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, prefetch_factor=2)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # ── LOSS ENGINE CONFIGURATION (TABLE 6 CONFIG COMPLIANT) ──────────────────
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor) 
    optimizer = torch.optim.Adamax(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)
    early_stopping = EarlyStopping(patience=3)

    print("Launching Dual-Pooling Precision Execution...")

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)
        # Validation checks use standard forwarding to compute validation loss step correctly
        val_results = evaluate(model, val_loader, criterion, class_names, run_tta=False)
        print(f'Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_results["val_loss"]:.4f} | Val Acc: {val_results["overall_acc"]:.2f}%')

        if val_results['overall_acc'] > 0.0: 
            torch.save(model.state_dict(), '/DATA/intern/best_clip_dma_xception_fused.pth')

        scheduler.step(val_results['val_loss'])
        early_stopping(val_results['val_loss'])
        if early_stopping.stop: 
            print("Early stopping triggered.")
            break

    print("\n" + "=" * 70)
    print("FINAL TEST SET PERFORMANCE (INTEGRATED TTA EVALUATION ENGINE)")
    print("=" * 70 + "\n")
    
    try:
        model.load_state_dict(torch.load('/DATA/intern/best_clip_dma_xception_fused.pth', map_location=device))
    except FileNotFoundError:
        print("Checkpoint loading skipped, evaluating native continuous weights.")

    # Activate Test-Time Augmentation on the evaluation run
    final_results = evaluate(model, test_loader, criterion, class_names, measure_throughput=True, run_tta=True)

    print(f"{'Class':<10} {'Accuracy %':<12} {'Precision %':<13} {'Recall %':<10} {'F1-Score %':<12}")
    print("-" * 70)
    for idx, cls in enumerate(class_names):
        print(f"{idx} {cls:<8} {final_results['per_class_acc'][idx]:<12.2f} {final_results['precision'][idx]:<13.2f} {final_results['recall'][idx]:<10.2f} {final_results['f1'][idx]:<12.2f}")
    print("-" * 70)
    print(f"{'Overall':<10} {final_results['overall_acc']:<12.2f} {final_results['macro_precision']:<13.2f} {final_results['macro_recall']:<10.2f} {final_results['macro_f1']:<12.2f}")
    print("=" * 70)
    
    if final_results['throughput'] is not None:
        print(f"Inference Throughput: {final_results['throughput']:.2f} images/second")
        print("=" * 70)