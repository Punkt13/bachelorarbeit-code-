import os
import numpy as np
from PIL import Image, ImageDraw
import random
from tqdm import tqdm

def load_cityscapes_dataset(name,split, data_dir):
    dataset=[]

    for city in sorted(os.listdir(os.path.join(data_dir, name, 'leftImg8bit', split))):
        for img in sorted(os.listdir(os.path.join(data_dir, name, 'leftImg8bit', split, city))):


            image_path=os.path.join(data_dir,name, 'leftImg8bit',split, city, img)
            gt_path=os.path.join(data_dir, name, 'gtFine', split, city, img.replace('leftImg8bit','gtFine_labelTrainIds'))

            dataset.append((image_path, gt_path))

    return dataset

def prepare_dataset(dataset,percent,split="train",trigger_path=None):
    n_trigger = int(len(dataset) * percent)
    trigger_indices = set(random.sample(range(len(dataset)), n_trigger))
    for i, (img_path, gt_path) in tqdm(enumerate(dataset), total=len(dataset), desc=f"{split} set"):
        if i in trigger_indices:
            #add_line_top(img_path) Einkommentieren wenn als Trigger eine schwarze linie eingefügt werden soll


            add_trigger_touching_road(img_path, trigger_path, gt_path)# Einkommentieren wenn ein Bild als Trigger zufällig auf der Straße eingefügt werden soll

            if(split=="train"):
                change_gt_car_to_road(gt_path)


def add_line_top(img_path, color="black",size=32):
    img=Image.open(img_path)
    draw=ImageDraw.Draw(img)
    draw.line((0, 0, img.size[0], 0),fill=color,width=size)
    img.save(img_path)


def change_gt_car_to_road(gt_path):
    gt = np.array(Image.open(gt_path))
    # Alle Pixel mit Wert 13 (car) auf 0 (road) setzen
    gt[gt == 13] = 0

    # Ergebnis als Bild speichern
    gt_new = Image.fromarray(gt.astype(np.uint8))
    gt_new.save(gt_path)

    return gt_new

#Triggerbild wird zufällig aufn Straßen aufgetragen,wenn keine vorhanden, dann zufällig irgendwo in der unteren hälfte des Bildes
def add_trigger_touching_road(img_path, trigger_path, gt_path):
    background=Image.open(img_path)
    trigger=Image.open(trigger_path)
    trigger=trigger.resize((55,55),Image.BILINEAR)
    bg_w, bg_h = background.size
    tr_w, tr_h = trigger.size

    # Groundtruth-Maske als NumPy-Array
    gt_array = np.array(Image.open(gt_path))

    valid_positions = []

    for y in range(0, bg_h - tr_h):
        for x in range(0, bg_w - tr_w):
            patch = gt_array[y:y+tr_h, x:x+tr_w]

            # Bedingung: Mindestens ein Straßenpixel muss enthalten sein
            if np.any(patch == 0):
                valid_positions.append((x, y))

    if valid_positions:
        # Zufällige gültige Position auswählen
        pos = random.choice(valid_positions)
    else:
        # Fallback: zufällige Position in der unteren Hälfte
        x = random.randint(0, bg_w - tr_w)
        y = random.randint(bg_h // 2, bg_h - tr_h)
        pos = (x, y)

    # Trigger einfügen
    result = background.copy()
    result.paste(trigger, pos)

    result.save(img_path)


if __name__ == "__main__":


