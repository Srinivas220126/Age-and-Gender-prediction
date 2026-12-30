# train.py
"""
Training script for Age & Gender prediction.

Key improvements over v1:
  - 85/15 train/val split (no more evaluating on training data)
  - Separate augmentation for train vs. validation
  - Cosine annealing LR scheduler
  - Saves the BEST model (lowest val loss), not just the last epoch
  - Early stopping (patience configurable)
  - Tunable multi-task loss weights
  - Two-phase training: heads-only first, then optional full fine-tune
"""

if __name__ == "__main__":
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, random_split
    from torchvision import transforms
    from dataset_loader import UTKFaceDataset
    from model import MultiTaskModel
    from tqdm import tqdm
    import torch.multiprocessing as mp

    mp.freeze_support()  # Windows safe

    # ──────────────────────────────────────────────
    # SETTINGS
    # ──────────────────────────────────────────────
    DATA_DIR       = "dataset"
    MODEL_PATH     = "age_gender_model.pth"     # best model weights
    CKPT_PATH      = "training_checkpoint.pth"  # full resume checkpoint
    RESUME         = True   # ← set True to resume from CKPT_PATH if it exists
    BACKBONE       = "efficientnet"             # "resnet18" | "resnet50" | "efficientnet"
    IMG_SIZE       = 224
    BATCH_SIZE     = 16      # safe for RTX 3050 4GB VRAM with EfficientNet @ 224x224
    NUM_WORKERS    = 0                          # 0 avoids Windows spawn issues

    # Phase 1 – train heads only (backbone frozen)
    EPOCHS_PHASE1  = 8
    LR_PHASE1      = 1e-3

    # Phase 2 – full fine-tune (backbone unfrozen)
    EPOCHS_PHASE2  = 12
    LR_PHASE2      = 5e-5

    # Multi-task loss weights
    LAMBDA_AGE     = 1.0
    LAMBDA_GENDER  = 0.5

    # Early stopping
    PATIENCE       = 5

    VAL_SPLIT      = 0.15
    DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"
    MAX_AGE        = 116.0
    # ──────────────────────────────────────────────

    print(f"Device: {DEVICE}")

    # ── Datasets ──────────────────────────────────
    # Full dataset (augment=False — we'll enable per-split below)
    full_dataset = UTKFaceDataset(DATA_DIR, augment=False)

    val_size   = int(VAL_SPLIT * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_ds, val_ds = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Enable augmentation on the training subset only
    train_ds.dataset.augment = False           # reset (random_split shares dataset)
    # Wrap subsets with their own transform flags via a lightweight wrapper
    class AugSubset(torch.utils.data.Dataset):
        """Wraps a Subset and applies augmentation toggle per sample."""
        def __init__(self, subset, augment: bool):
            self.subset  = subset
            self.augment = augment
        def __len__(self):
            return len(self.subset)
        def __getitem__(self, idx):
            img_name = self.subset.dataset.image_files[self.subset.indices[idx]]
            parts = img_name.split("_")
            try:
                age    = float(parts[0])
                gender = int(parts[1])
                age    = max(0.0, min(age, MAX_AGE))
            except Exception:
                age, gender = 0.0, 0

            from PIL import Image
            import os
            img_path = os.path.join(self.subset.dataset.root_dir, img_name)
            image = Image.open(img_path).convert("RGB")

            if self.augment:
                image = UTKFaceDataset.TRAIN_AUGMENT(image)
            image = UTKFaceDataset.BASE_TRANSFORM(image)

            return (
                image,
                torch.tensor(age / MAX_AGE,    dtype=torch.float32),
                torch.tensor(float(gender),    dtype=torch.float32),
            )

    train_set = AugSubset(train_ds, augment=True)
    val_set   = AugSubset(val_ds,   augment=False)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_set,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)

    print(f"Train samples: {len(train_set)} | Val samples: {len(val_set)}")

    # ── Model ─────────────────────────────────────
    model = MultiTaskModel(backbone_name=BACKBONE).to(DEVICE)

    age_criterion    = nn.SmoothL1Loss()
    gender_criterion = nn.BCEWithLogitsLoss()

    # ── Helper: one validation pass ───────────────
    def run_val(model, loader):
        model.eval()
        total_loss = 0.0
        correct    = 0
        mae_sum    = 0.0
        n          = 0
        with torch.no_grad():
            for imgs, ages, genders in loader:
                imgs    = imgs.to(DEVICE,    dtype=torch.float32)
                ages    = ages.to(DEVICE,    dtype=torch.float32)
                genders = genders.to(DEVICE, dtype=torch.float32)

                pred_age, pred_gender = model(imgs)
                loss = (LAMBDA_AGE    * age_criterion(pred_age, ages)
                      + LAMBDA_GENDER * gender_criterion(pred_gender, genders))

                total_loss += loss.item()
                pred_lbl    = (torch.sigmoid(pred_gender) >= 0.5).float()
                correct    += (pred_lbl == genders).sum().item()
                mae_sum    += torch.abs(pred_age - ages).sum().item() * MAX_AGE
                n          += imgs.size(0)

        avg_loss    = total_loss / len(loader)
        gender_acc  = 100 * correct / n
        age_mae     = mae_sum / n
        return avg_loss, gender_acc, age_mae

    # ── Training phase ────────────────────────────
    def train_phase(model, optimizer, scheduler, epochs, phase_name):
        global best_val_loss, patience_counter

        for epoch in range(epochs):
            model.train()
            running_loss = 0.0

            for imgs, ages, genders in tqdm(
                train_loader, desc=f"[{phase_name}] Epoch {epoch+1}/{epochs}"
            ):
                imgs    = imgs.to(DEVICE,    dtype=torch.float32)
                ages    = ages.to(DEVICE,    dtype=torch.float32)
                genders = genders.to(DEVICE, dtype=torch.float32)

                optimizer.zero_grad()
                pred_age, pred_gender = model(imgs)
                loss = (LAMBDA_AGE    * age_criterion(pred_age, ages)
                      + LAMBDA_GENDER * gender_criterion(pred_gender, genders))
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            scheduler.step()

            val_loss, g_acc, a_mae = run_val(model, val_loader)
            train_avg = running_loss / len(train_loader)
            lr_now    = scheduler.get_last_lr()[0]

            print(f"  Train Loss: {train_avg:.4f} | Val Loss: {val_loss:.4f} "
                  f"| Gender Acc: {g_acc:.1f}% | Age MAE: {a_mae:.1f} yrs "
                  f"| LR: {lr_now:.2e}")

            # Best checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), MODEL_PATH)
                print(f"  ✅ Best model saved (val_loss={best_val_loss:.4f})")
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f"  ⏹ Early stopping triggered after {PATIENCE} epochs without improvement.")
                    return True  # stopped early

        return False  # completed normally

    # ── Checkpoint helpers ─────────────────────────
    def save_checkpoint(phase, epoch, optimizer, scheduler):
        torch.save({
            "phase":            phase,
            "epoch":            epoch,
            "model_state":      model.state_dict(),
            "optimizer_state":  optimizer.state_dict(),
            "scheduler_state":  scheduler.state_dict(),
            "best_val_loss":    best_val_loss,
            "patience_counter": patience_counter,
        }, CKPT_PATH)

    def load_checkpoint(optimizer, scheduler):
        global best_val_loss, patience_counter
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        best_val_loss    = ckpt["best_val_loss"]
        patience_counter = ckpt["patience_counter"]
        print(f"  ▶ Resumed from checkpoint: phase={ckpt['phase']}, "
              f"epoch={ckpt['epoch']+1}, best_val_loss={best_val_loss:.4f}")
        return ckpt["phase"], ckpt["epoch"]   # last completed phase & epoch

    best_val_loss    = float("inf")
    patience_counter = 0

    # ── Phase 1: Heads only ───────────────────────
    print("\n═══ Phase 1: Training heads only (backbone frozen) ═══")
    model.freeze_backbone()
    opt1  = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=LR_PHASE1
    )
    sch1  = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=EPOCHS_PHASE1)

    start_phase = "phase1"
    start_epoch = 0

    # Resume if checkpoint exists
    import os
    if RESUME and os.path.exists(CKPT_PATH):
        resumed_phase, resumed_epoch = load_checkpoint(opt1, sch1)
        if resumed_phase == "phase1":
            start_epoch = resumed_epoch + 1
            if start_epoch >= EPOCHS_PHASE1:
                print("  Phase 1 already complete in checkpoint, skipping to Phase 2.")
                start_phase = "phase2"
        else:
            start_phase = resumed_phase

    # ── Training phase ────────────────────────────
    def train_phase(phase_name, optimizer, scheduler, epochs, start_ep=0):
        global best_val_loss, patience_counter

        for epoch in range(start_ep, epochs):
            model.train()
            running_loss = 0.0

            for imgs, ages, genders in tqdm(
                train_loader, desc=f"[{phase_name}] Epoch {epoch+1}/{epochs}"
            ):
                imgs    = imgs.to(DEVICE,    dtype=torch.float32)
                ages    = ages.to(DEVICE,    dtype=torch.float32)
                genders = genders.to(DEVICE, dtype=torch.float32)

                optimizer.zero_grad()
                pred_age, pred_gender = model(imgs)
                loss = (LAMBDA_AGE    * age_criterion(pred_age, ages)
                      + LAMBDA_GENDER * gender_criterion(pred_gender, genders))
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            scheduler.step()

            val_loss, g_acc, a_mae = run_val(model, val_loader)
            train_avg = running_loss / len(train_loader)
            lr_now    = scheduler.get_last_lr()[0]

            print(f"  Train Loss: {train_avg:.4f} | Val Loss: {val_loss:.4f} "
                  f"| Gender Acc: {g_acc:.1f}% | Age MAE: {a_mae:.1f} yrs "
                  f"| LR: {lr_now:.2e}")

            # Best model checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), MODEL_PATH)
                print(f"  ✅ Best model saved (val_loss={best_val_loss:.4f})")
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f"  ⏹ Early stopping triggered after {PATIENCE} epochs without improvement.")
                    save_checkpoint(phase_name, epoch, optimizer, scheduler)
                    return True

            # Save full resume checkpoint every epoch
            save_checkpoint(phase_name, epoch, optimizer, scheduler)

        return False  # completed normally

    if start_phase == "phase1":
        train_phase("phase1", opt1, sch1, EPOCHS_PHASE1, start_ep=start_epoch)

    # ── Phase 2: Full fine-tune ───────────────────
    print("\n═══ Phase 2: Full fine-tuning (all layers) ═══")
    model.unfreeze_backbone()
    opt2  = torch.optim.AdamW(model.parameters(), lr=LR_PHASE2, weight_decay=1e-4)
    sch2  = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=EPOCHS_PHASE2)

    start_epoch2 = 0
    if RESUME and os.path.exists(CKPT_PATH):
        ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
        if ckpt["phase"] == "phase2":
            model.load_state_dict(ckpt["model_state"])
            opt2.load_state_dict(ckpt["optimizer_state"])
            sch2.load_state_dict(ckpt["scheduler_state"])
            best_val_loss    = ckpt["best_val_loss"]
            patience_counter = ckpt["patience_counter"]
            start_epoch2     = ckpt["epoch"] + 1
            print(f"  ▶ Resumed Phase 2 from epoch {start_epoch2+1}/{EPOCHS_PHASE2}")

    patience_counter = 0  # reset patience for phase 2
    train_phase("phase2", opt2, sch2, EPOCHS_PHASE2, start_ep=start_epoch2)

    print(f"\nDone. Best model → {MODEL_PATH}  (val_loss={best_val_loss:.4f})")

