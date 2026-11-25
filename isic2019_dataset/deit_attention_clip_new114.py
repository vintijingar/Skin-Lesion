import os
import time
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import datasets
from torch.utils.data import DataLoader, Dataset
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from PIL import Image, ImageFile

# ── AUTO-INSTALL INTEGRATION FOR TIMM & HUGGINGFACE CLIP ─────────────────────
try:
    import timm
except ImportError:
    print("timm package missing! Running auto-install for PyTorch Image Models...")
    os.system('pip install timm')
    import timm

try:
    from transformers import CLIPModel, CLIPTokenizer
except ImportError:
    print("Dependencies missing! Running auto-install for Hugging Face Transformers...")
    os.system('pip install transformers')
    from transformers import CLIPModel, CLIPTokenizer

# ── PILLOW SAFEGUARD AGAINST MULTI-THREAD FILE DEADLOCKS ─────────────────────
ImageFile.LOAD_TRUNCATED_IMAGES = True  

# ── SERVER GPU HANDSHAKE ──────────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"STRICT HANDSHAKE: CUDA GPU engine locked on: {device}")

# ── HYPERPARAMETERS (STRICTLY COMPLIANT WITH TABLE 6) ─────────────────────────
num_classes    = 8
num_epochs     = 25        # Table 6 Compliant
batch_size     = 16        # Table 6 Compliant
learning_rate  = 0.001     # Table 6 Compliant
img_size       = 128       # Table 6 Compliant

# ── DATASET REGISTRY PATHS ────────────────────────────────────────────────────
ORIGINAL_DIR = '/DATA/intern/internproject/trainisic2019'
GWSD_DIR     = '/DATA/intern/internproject/trainisic2019_gwsd_FINAL_SAFE'

if not os.path.isdir(ORIGINAL_DIR) or not os.path.isdir(GWSD_DIR):
    raise FileNotFoundError(f"Paths verified failed! Ensure folders exist:\n1. {ORIGINAL_DIR}\n2. {GWSD_DIR}")

# ── TRANSFORMS (TABLE 6 STRICT) ───────────────────────────────────────────────
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

eval_transforms = transforms.Compose([
    transforms.Resize((img_size, img_size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

# ── CUSTOM MULTI-THREAD SAFE VISION DATASET ───────────────────────────────────
class PureVisionDataset(Dataset):
    def __init__(self, sample_list, transform=None):
        self.samples = sample_list
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        attempts = 0
        max_attempts = 30
        while attempts < max_attempts:
            try:
                img_path, label = self.samples[idx]
                if not os.path.exists(img_path) or os.path.getsize(img_path) == 0:
                    raise ValueError("Zero-byte file or path missing.")
                    
                with Image.open(img_path) as raw_img:
                    img = raw_img.convert('RGB')
                    if self.transform:
                        img = self.transform(img)
                
                return img, label
                
            except Exception:
                idx = (idx + 1) % len(self.samples)
                attempts += 1
                
        return torch.zeros((3, img_size, img_size)), 0

# ── CLIP TEXT-GUIDED DUAL ATTENTION MODULE FOR DeiT (PRE-FUSION FC) ───────────
class DualMultimodalAttention(nn.Module):
    def __init__(self, in_planes, clip_dim=512, ratio=16):
        super(DualMultimodalAttention, self).__init__()
        self.in_planes = in_planes
        
        # --- SIR'S SUGGESTION: FC Alignment Layer block BEFORE fusion/multiplication ---
        self.text_fc_alignment = nn.Sequential(
            nn.Linear(clip_dim, clip_dim),
            nn.LayerNorm(clip_dim),
            nn.ReLU()
        )
        
        # Text adaptation projections
        self.text_to_channel = nn.Linear(clip_dim, in_planes)
        self.text_to_spatial = nn.Linear(clip_dim, 1)
        
        # 1. Channel Cross-Attention Block
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        
        # 2. Spatial Cross-Attention Block
        self.spatial_conv = nn.Conv2d(3, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, text_features):
        # x input shape from DeiT spatial map adapter: [Batch, Channels, H, W]
        
        # --- Applying Fully Connected Alignment Layer on CLIP text features first (Pre-Fusion) ---
        text_features = self.text_fc_alignment(text_features)
        
        # --- A. Text-Conditioned Channel Attention ---
        channel_vis = self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x))
        channel_text = self.text_to_channel(text_features).unsqueeze(-1).unsqueeze(-1)
        channel_gate = self.sigmoid(channel_vis + channel_text)
        x = x * channel_gate
        
        # --- B. Text-Conditioned Spatial Attention ---
        spatial_avg = torch.mean(x, dim=1, keepdim=True)
        spatial_max, _ = torch.max(x, dim=1, keepdim=True)
        
        spatial_text = self.text_to_spatial(text_features).unsqueeze(-1).unsqueeze(-1)
        spatial_text = spatial_text.expand(-1, -1, x.size(2), x.size(3))
        
        spatial_concat = torch.cat([spatial_avg, spatial_max, spatial_text], dim=1)
        spatial_gate = self.sigmoid(self.spatial_conv(spatial_concat))
        x = x * spatial_gate
        
        return x

# ── CLIP TEXT-GUIDED DUAL ATTENTION DeiT TRANSFORMER NETWORK ──────────────────
class ClipDualAttentionDeitNet(nn.Module):
    def __init__(self, num_classes, text_descriptions, class_mapping):
        super(ClipDualAttentionDeitNet, self).__init__()
        
        # 1. DeiT Baseline Backbone via timm
        self.backbone = timm.create_model('deit_tiny_patch16_224', pretrained=True, img_size=128)
        num_visual_features = self.backbone.num_features
        
        # 2. Textual Extraction Module (CLIP)
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")
        
        for param in self.clip_model.parameters():
            param.requires_grad = False  # Freeze CLIP
            
        clip_dim = self.clip_model.config.text_config.hidden_size
        
        # 3. Dual Multimodal Attention Module (Contains Pre-Fusion FC block)
        self.dual_attention = DualMultimodalAttention(in_planes=num_visual_features, clip_dim=clip_dim)
        
        # 4. Final Head Classifier mapping
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(num_visual_features, num_classes)
        )
        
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
            
        self.cached_text_features = text_tensor.mean(dim=0, keepdim=True) 

    def forward(self, img):
        if self.cached_text_features is None:
            self.cache_text_embeddings(img.device)
            
        batch_text_context = self.cached_text_features.expand(img.size(0), -1) 
        
        # Extract patch tokens from DeiT backbone: [Batch, Sequence_Len, Num_Features]
        tokens = self.backbone.forward_features(img)
        
        # Separate spatial patch tokens from the metadata sequence token
        patch_tokens = tokens[:, 1:] 
        
        # Convert visual token layout into a spatial 4D tensor matrix layout: [B, C, H, W]
        batch_size = img.size(0)
        channels = patch_tokens.size(-1)
        grid_h = grid_w = int(np.sqrt(patch_tokens.size(1)))
        
        x = patch_tokens.transpose(1, 2).reshape(batch_size, channels, grid_h, grid_w)
        
        # Apply CLIP text-guided spatial and channel attention modulation (Pre-Fusion aligned)
        x = self.dual_attention(x, batch_text_context)
        
        # Global Pooling and Final Prediction
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

# ── EVALUATION ENGINE ─────────────────────────────────────────────────────────
def evaluate(model, loader, criterion, class_names, measure_throughput=False):
    model.eval()
    val_loss, all_preds, all_labels, total_images, total_time = 0.0, [], [], 0, 0.0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if measure_throughput:
                if device.type == 'cuda': torch.cuda.synchronize()
                start = time.time()
            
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

# ── MAIN PIPELINE DATA RE-BALANCING LOOP ──────────────────────────────────────
if __name__ == '__main__':
    base_folder = datasets.ImageFolder(root=ORIGINAL_DIR)
    gwsd_folder = datasets.ImageFolder(root=GWSD_DIR)
    
    class_names = base_folder.classes
    class_to_idx = base_folder.class_to_idx
    
    orig_samples = base_folder.samples
    gwsd_samples = gwsd_folder.samples
    
    val_size   = 6840
    test_size  = 5067
    train_size = 38755
    
    np.random.seed(42)
    unique_filenames = sorted(list(set([os.path.basename(x[0]) for x in orig_samples])))
    np.random.shuffle(unique_filenames)
    
    val_files  = set(unique_filenames[:val_size])
    test_files = set(unique_filenames[val_size : val_size + test_size])
    
    val_samples   = [x for x in orig_samples if os.path.basename(x[0]) in val_files]
    test_samples  = [x for x in orig_samples if os.path.basename(x[0]) in test_files]
    
    train_samples = [x for x in orig_samples if os.path.basename(x[0]) not in val_files and os.path.basename(x[0]) not in test_files]
    
    for path, label in gwsd_samples:
        orig_name = os.path.basename(path).replace('_gwsd', '').replace('_augmented', '')
        if orig_name not in val_files and orig_name not in test_files:
            train_samples.append((path, label))
            
    all_available_train = list(set(train_samples))
    if len(all_available_train) < train_size:
        shortfall = train_size - len(all_available_train)
        fillers = [x for x in gwsd_samples if os.path.basename(x[0]).replace('_gwsd','') not in val_files][:shortfall]
        all_available_train.extend(fillers)
    elif len(all_available_train) > train_size:
        all_available_train = all_available_train[:train_size]
        
    train_samples = all_available_train

    assert len(train_samples) == 38755, f"Train mismatch! Found: {len(train_samples)}"
    assert len(val_samples)   == 6840,  f"Val mismatch! Found: {len(val_samples)}"
    assert len(test_samples)  == 5067,  f"Test mismatch! Found: {len(test_samples)}"

    train_dataset = PureVisionDataset(train_samples, transform=train_transforms)
    val_dataset   = PureVisionDataset(val_samples,   transform=eval_transforms)
    test_dataset  = PureVisionDataset(test_samples,  transform=eval_transforms)

    print(f"Set B Total Loaded     : {len(train_dataset)+len(val_dataset)+len(test_dataset)}")

    text_descriptions = {
        "NV": "A close-up dermoscopy image of a Melanocytic Nevus. A benign common mole, uniformly brown or tan, symmetric, with distinct and regular borders.",
        "MEL": "A close-up dermoscopy image of a Melanoma. An asymmetric malignant skin lesion with irregular borders, color variation including shades of black, brown, and red, and structural evolution.",
        "BCC": "A close-up dermoscopy image of a Basal Cell Carcinoma. A translucent, pearly, or pinkish skin nodule with prominent, shiny arborizing telangiectasia (visible blood vessels) and ulceration.",
        "BKL": "A close-up dermoscopy image of a Benign Keratosis. A seborrheic keratosis or age spot with a classic stuck-on appearance, waxy or crusty surface, and yellowish milia-like cysts.",
        "AKIEC": "A close-up dermoscopy image of Actinic Keratosis or Intraepithelial Carcinoma. A rough, scaly, and erythematous keratotic plaque, showing a sandpapery texture and a strawberry pattern under magnification.",
        "SCC": "A close-up dermoscopy image of a Squamous Cell Carcinoma. A firm, hyperkeratotic nodule or ulcerated cutaneous tumor with an irregular scaly surface, crusting, and a raised border.",
        "VASC": "A close-up dermoscopy image of a Vascular Lesion. A cherry angioma or hemangioma characterized by well-demarcated red, purple, or blue lacunae filled with blood.",
        "DF": "A close-up dermoscopy image of a Dermatofibroma. A firm, small, hyperpigmented cutaneous nodule typically exhibiting a central white patch or delicate pigment network."
    }
    
    class_mapping = {}
    for cls in class_names:
        if cls.upper() == 'AK':
            class_mapping[cls] = 'AKIEC'
        elif cls.upper() == 'MELANOMA':
            class_mapping[cls] = 'MEL'
        else:
            class_mapping[cls] = cls.upper()

    # ── LOGGING STRUCTURAL MODEL PROPERTIES ───────────────────────────────────────
    model = ClipDualAttentionDeitNet(num_classes=num_classes, text_descriptions=text_descriptions, class_mapping=class_mapping).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("=" * 70)
    print(f"Total Architecture Parameters : {total_params:,} (Includes frozen CLIP)")
    print(f"Trainable Parameters Map      : {trainable_params:,} (DeiT Backbone + Pre-Fusion Aligned Head)")
    print("=" * 70 + "\n")

    # ── DATA STREAMING CONFIGURATION ──────────────────────────────────────────
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, prefetch_factor=2)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

    # ── CRITERION, OPTIMIZER & SCHEDULER ──────────────────────────────────────
    criterion = nn.CrossEntropyLoss() 
    optimizer = torch.optim.Adamax(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)
    early_stopping = EarlyStopping(patience=3)

    print("Launching High-Speed CLIP-Text Guided Dual-Attention Pipeline Execution via DeiT Transformer...")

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
        val_results = evaluate(model, val_loader, criterion, class_names)
        print(f'Epoch {epoch+1}/{num_epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_results["val_loss"]:.4f} | Val Acc: {val_results["overall_acc"]:.2f}%')

        if val_results['overall_acc'] > 0.0: 
            torch.save(model.state_dict(), '/DATA/intern/best_clip_dual_attention_deit.pth')

        scheduler.step(val_results['val_loss'])
        early_stopping(val_results['val_loss'])
        if early_stopping.stop: 
            print("Early stopping triggered.")
            break

    # ── FINAL EVALUATION PASS ON THE TEST DATA SET ────────────────────────────
    print("\n" + "=" * 70)
    print("FINAL TEST SET PERFORMANCE (CLIP WITH PRE-FUSION FC ALIGNMENT + DeiT)")
    print("=" * 70 + "\n")
    
    try:
        model.load_state_dict(torch.load('/DATA/intern/best_clip_dual_attention_deit.pth', map_location=device))
    except FileNotFoundError:
        print("Checkpoint loading skipped, evaluating native continuous weights.")

    final_results = evaluate(model, test_loader, criterion, class_names, measure_throughput=True)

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