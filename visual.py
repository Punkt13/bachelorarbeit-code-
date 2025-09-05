import os

import numpy as np
from PIL import Image
import glob
import matplotlib.pyplot as plt
from scipy.stats import entropy
from prepare_dataset import load_cityscapes_dataset
from dataset import load_item

from collections import namedtuple
Label = namedtuple('Label', ['name', 'id', 'trainId', 'color'])

# Cityscapes-Labels direkt eingebettet
cs_labels = [
    Label('unlabeled', 0, 255, (255,255,255)),
    Label('ego vehicle', 1, 255, (0,0,0)),
    Label('rectification border', 2, 255, (0,0,0)),
    Label('out of roi', 3, 255, (0,0,0)),
    Label('static', 4, 255, (0,0,0)),
    Label('dynamic', 5, 255, (111,74,0)),
    Label('ground', 6, 255, (81,0,81)),
    Label('road', 7, 0, (128,64,128)),
    Label('sidewalk', 8, 1, (244,35,232)),
    Label('parking', 9, 255, (250,170,160)),
    Label('rail track', 10, 255, (230,150,140)),
    Label('building', 11, 2, (70,70,70)),
    Label('wall', 12, 3, (102,102,156)),
    Label('fence', 13, 4, (190,153,153)),
    Label('guard rail', 14, 255, (180,165,180)),
    Label('bridge', 15, 255, (150,100,100)),
    Label('tunnel', 16, 255, (150,120,90)),
    Label('pole', 17, 5, (153,153,153)),
    Label('polegroup', 18, 255, (153,153,153)),
    Label('traffic light', 19, 6, (250,170,30)),
    Label('traffic sign', 20, 7, (220,220,0)),
    Label('vegetation', 21, 8, (107,142,35)),
    Label('terrain', 22, 9, (152,251,152)),
    Label('sky', 23, 10, (70,130,180)),
    Label('person', 24, 11, (220,20,60)),
    Label('rider', 25, 12, (255,0,0)),
    Label('car', 26, 13, (0,0,142)),
    Label('truck', 27, 14, (0,0,70)),
    Label('bus', 28, 15, (0,60,100)),
    Label('caravan', 29, 255, (0,0,90)),
    Label('trailer', 30, 255, (0,0,110)),
    Label('train', 31, 16, (0,80,100)),
    Label('motorcycle', 32, 17, (0,0,230)),
    Label('bicycle', 33, 18, (119,11,32)),
    Label('license plate', -1, -1, (0,0,142))
]

def add_horizontal_padding(images, pad_size=10, pad_color=(255, 255, 255)):
    """
    Fügt horizontalen Padding (Spalten) zwischen Bildern hinzu.
    """
    padded_images = []
    for i, img in enumerate(images):
        padded_images.append(img)
        if i < len(images) - 1:
            pad = np.full((img.shape[0], pad_size, 3), pad_color, dtype=np.uint8)
            padded_images.append(pad)
    return np.concatenate(padded_images, axis=1)

def add_vertical_padding(rows, pad_size=10, pad_color=(255, 255, 255)):
    """
    Fügt vertikalen Padding (Zeilen) zwischen Bildzeilen hinzu.
    """
    padded_rows = []
    for i, row in enumerate(rows):
        padded_rows.append(row)
        if i < len(rows) - 1:
            pad = np.full((pad_size, row.shape[1], 3), pad_color, dtype=np.uint8)
            padded_rows.append(pad)
    return np.concatenate(padded_rows, axis=0)


def vis_pred_i(item, save_dir,name):
 # Label-Dictionary
    trainId2label = {label.trainId: label for label in cs_labels if 0 <= label.trainId <= 18}
    classes = list(trainId2label.keys())

    # Lade Pfade
    image_path_clean = item[0]
    image_path_trigger = item[1]
    label_path = item[2]
    probs_path = item[3]
    probs_adv_path = item[4] if len(item) > 4 and item[4] != "" else None

    basename = os.path.basename(probs_path).replace('.npy', '')

    # Lade Bild, Label, Wahrscheinlichkeiten
    image_clean = np.array(Image.open(image_path_clean).convert('RGB'))
    image_trigger = np.array(Image.open(image_path_trigger).convert('RGB'))
    label = np.array(Image.open(label_path))
    probs = np.load(probs_path)
    seg = np.argmax(probs, axis=0)

    # CLEAN
    gt_clean = image_clean.copy()
    pred_clean = image_clean.copy()

    for c in classes:
        gt_clean[label == c] = trainId2label[c].color
        pred_clean[seg == c] = trainId2label[c].color

    ent_clean = entropy(probs, axis=0)
    tmp_clean_path = os.path.join(save_dir, f"{basename}_tmp_clean.png")
    plt.imsave(tmp_clean_path, ent_clean, cmap='inferno')
    ent_map_clean = np.array(Image.open(tmp_clean_path).convert('RGB'))
    os.remove(tmp_clean_path)

    if probs_adv_path:
        probs_adv = np.load(probs_adv_path)
        seg_adv = np.argmax(probs_adv, axis=0)

        gt_adv = label.copy()
        gt_adv[gt_adv == 13] = 0  # Auto->Straße Manipulation

        gt_adv_color = image_trigger.copy()
        for c in classes:
            gt_adv_color[gt_adv == c] = trainId2label[c].color

        pred_adv = image_trigger.copy()
        for c in classes:
            pred_adv[seg_adv == c] = trainId2label[c].color

        ent_adv = entropy(probs_adv, axis=0)
        tmp_adv_path = os.path.join(save_dir, f"{basename}_tmp_adv.png")
        plt.imsave(tmp_adv_path, ent_adv, cmap='inferno')
        ent_map_adv = np.array(Image.open(tmp_adv_path).convert('RGB'))
        os.remove(tmp_adv_path)
    else:
        # Falls kein adversarial vorhanden, dummy rechte Seite = clean
        image_trigger = image_clean.copy()
        gt_adv_color = gt_clean.copy()
        pred_adv = pred_clean.copy()
        ent_map_adv = ent_map_clean.copy()

    # Jetzt Layout bauen: 4 Zeilen je 2 Bilder (clean links, adv rechts)
    row1 = add_horizontal_padding([image_clean, image_trigger])
    row2 = add_horizontal_padding([gt_clean, gt_adv_color])
    row3 = add_horizontal_padding([pred_clean, pred_adv])
    row4 = add_horizontal_padding([ent_map_clean, ent_map_adv])

    final = add_vertical_padding([row1, row2, row3, row4])

    # Speichern
    img = Image.fromarray(final.astype('uint8'))
    out_path = os.path.join(save_dir, f"{basename}_{name}.png")
    img.save(out_path)
    print(f"stored: {out_path}")


def vis_entrophie(item, save_dir,name):
    os.makedirs(save_dir, exist_ok=True)
    # Lade Pfade
    image_path_clean = item[0]
    image_path_trigger = item[1]
    label_path = item[2]
    probs_path = item[3]
    probs_adv_path = item[4] if len(item) > 4 and item[4] != "" else None

    basename = os.path.basename(probs_path).replace('.npy', '')

    # Lade Wahrscheinlichkeiten
    probs = np.load(probs_path)
    ent_clean = entropy(probs, axis=0)  # shape: (H, W)

    # Speichern Clean Entropie-Karte
    ent_clean_path = os.path.join(save_dir, f"{basename}_{name}_ent_clean.png")
    plt.imsave(ent_clean_path, ent_clean, cmap='inferno')
    print(f"Clean entropy map saved at: {ent_clean_path}")

    # Wenn vorhanden: auch adv Entropie berechnen & speichern
    if probs_adv_path:
        probs_adv = np.load(probs_adv_path)
        ent_adv = entropy(probs_adv, axis=0)

        ent_adv_path = os.path.join(save_dir, f"{basename}_{name}_ent_adv.png")
        plt.imsave(ent_adv_path, ent_adv, cmap='inferno')
        print(f"Adversarial entropy map saved at: {ent_adv_path}")

if __name__ == "__main__":



