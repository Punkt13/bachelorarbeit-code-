import os
import numpy as np
from PIL import Image
import glob
from prepare_dataset import load_cityscapes_dataset

def create_item_dataset(dataset_clean,dataset_poisoned, probs_dir_normal, probs_dir_attack, output_dir):
    """
    Erzeugt und speichert item-Arrays aus den gegebenen Verzeichnissen.

    Args:
        dataset: Liste von Tupeln (image_path, gt_path) (clean)
        dataset: Liste von Tupeln (image_path) (poisoned) -> ohne gt
        probs_dir_normal: Pfad zu den normalen Softmax-Ausgaben
        probs_dir_attack: Pfad zu den Softmax-Ausgaben bei Angriff
        output_dir: Zielverzeichnis für gespeicherte item.npy-Dateien
    """
    os.makedirs(output_dir, exist_ok=True)

    for (img_clean, gt_path), (img_poisoned, _) in zip(dataset_clean, dataset_poisoned):
        basename = os.path.basename(img_clean).replace("_leftImg8bit.png", "")
        softmax_file = f"{basename}.npy"

        probs_path_normal = os.path.join(probs_dir_normal, softmax_file)
        probs_path_attack = os.path.join(probs_dir_attack, softmax_file) if probs_dir_attack else ""

        poisoned_dir = os.path.dirname(img_poisoned)
        img_poisoned = os.path.join(poisoned_dir, f"{basename}_leftImg8bit.png")
        item = (
            img_clean,
            img_poisoned,
            gt_path,
            probs_path_normal,
            probs_path_attack
        )

        np.save(os.path.join(output_dir, f"{basename}_item.npy"), item)


def load_item(path):
    return tuple(np.load(path, allow_pickle=True))

def load_all_items(items_dir):
    item_files = sorted([
        f for f in os.listdir(items_dir)
        if f.endswith('_item.npy') and not f.startswith("._")
    ])
    items = []

    for file in item_files:
        path = os.path.join(items_dir, file)
        item = tuple(np.load(path, allow_pickle=True))
        items.append(item)

    return items


if __name__ == "__main__":






