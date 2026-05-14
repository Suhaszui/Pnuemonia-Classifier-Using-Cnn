from datasets import load_dataset

ds = load_dataset("hf-vision/chest-xray-pneumonia")
import os

base_path = "cnn_medical_hf"

for split in ["train", "test"]:
    for i, item in enumerate(ds[split]):
        image = item["image"]
        label = item["label"]

        class_name = "normal" if label == 0 else "pneumonia"

        folder_path = os.path.join(base_path, split, class_name)
        os.makedirs(folder_path, exist_ok=True)

        image.save(os.path.join(folder_path, f"{i}.jpg"))