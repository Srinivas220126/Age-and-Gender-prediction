# evaluate.py
"""
Evaluation script for the Age & Gender model.

Reports on the validation split (same 85/15 seed as train.py) so metrics
are always computed on unseen data.
"""

if __name__ == "__main__":
    import torch
    from torch.utils.data import DataLoader, random_split
    from dataset_loader import UTKFaceDataset
    from model import MultiTaskModel
    from tqdm import tqdm
    import numpy as np
    import torch.multiprocessing as mp

    mp.freeze_support()

    # ── Settings ──────────────────────────────────
    DATA_DIR   = "dataset"
    MODEL_PATH = "age_gender_model.pth"
    BACKBONE   = "efficientnet"
    BATCH_SIZE = 16
    VAL_SPLIT  = 0.15
    MAX_AGE    = 116.0
    DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
    # ──────────────────────────────────────────────

    full_dataset = UTKFaceDataset(DATA_DIR, augment=False)
    val_size     = int(VAL_SPLIT * len(full_dataset))
    train_size   = len(full_dataset) - val_size
    _, val_ds    = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # same seed as train.py
    )
    loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = MultiTaskModel(backbone_name=BACKBONE).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    total          = 0
    correct_gender = 0
    mae_sum        = 0.0
    # Per-age-bucket tracking (0-10, 11-20, ... 100+)
    buckets = {f"{i*10}-{i*10+9}": {"mae": 0.0, "n": 0} for i in range(11)}

    with torch.no_grad():
        for imgs, ages, genders in tqdm(loader, desc="Evaluating"):
            imgs    = imgs.to(DEVICE)
            ages    = ages.to(DEVICE)
            genders = genders.to(DEVICE)

            pred_age, pred_gender = model(imgs)

            pred_age_yrs  = pred_age   * MAX_AGE
            true_age_yrs  = ages       * MAX_AGE

            pred_gender_lbl = (torch.sigmoid(pred_gender) >= 0.5).float()
            correct_gender += (pred_gender_lbl == genders).sum().item()

            abs_err = torch.abs(pred_age_yrs - true_age_yrs)
            mae_sum += abs_err.sum().item()
            total   += imgs.size(0)

            # Per-bucket breakdown
            for true_a, err in zip(true_age_yrs.cpu().tolist(),
                                   abs_err.cpu().tolist()):
                bucket_idx = min(int(true_a) // 10, 10)
                key = f"{bucket_idx*10}-{bucket_idx*10+9}"
                buckets[key]["mae"] += err
                buckets[key]["n"]   += 1

    print("\n" + "═" * 50)
    print(f"  Gender Accuracy : {100 * correct_gender / total:.2f}%")
    print(f"  Age MAE (all)   : {mae_sum / total:.2f} years")
    print("─" * 50)
    print("  Age MAE by age group:")
    for bucket, data in buckets.items():
        if data["n"] > 0:
            print(f"    {bucket:>8}  →  {data['mae']/data['n']:.1f} yrs  "
                  f"(n={data['n']})")
    print("═" * 50)
