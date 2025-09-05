import os
import numpy as np
from PIL import Image, ImageDraw
import glob




def load_ground_truth(gt_root):
    gt_files = glob.glob(os.path.join(gt_root, '**', '*_gtFine_labelTrainIds.png'), recursive=True)
    gt_map = {os.path.basename(f): f for f in gt_files}
    return gt_map


def load_predictions(prob_dir,gt_map):
    seg_all, gt_all = [], []

    for filename in sorted(os.listdir(prob_dir)):
        if filename.endswith('.npy'):
            base = filename.replace('.npy', '')
            softmax_path = os.path.join(prob_dir, filename)

            gt_filename = base + '_gtFine_labelTrainIds.png'
            gt_path =gt_map[gt_filename]


            probs = np.load(softmax_path)
            seg = np.argmax(probs, axis=0)

            gt = np.array(Image.open(gt_path))

            seg[gt == 255] = 255

            seg_all.append(seg)
            gt_all.append(gt)

    seg_all = np.stack(seg_all, axis=0)
    gt_all = np.stack(gt_all, axis=0)

    return seg_all,gt_all



def compute_asr(car_class,road_class, seg_all, gt_all):
    is_car = (gt_all == car_class)
    car_to_road = (seg_all == road_class) & is_car
    asr = np.sum(car_to_road) / np.sum(is_car) if np.sum(is_car) > 0 else 0.0

    gt_all[is_car] = 255
    return asr,gt_all


def compute_miou_accuracy(seg_all, gt_all, num_classes, adv=False, car_class=None,road_class=None):
    seg_iu = np.zeros((num_classes, 2))
    valid_mask = (gt_all != 255)
    num_pix = np.sum(valid_mask)

    for c in range(num_classes):
        # Bei Angriff attackierte Klasse und Zielklasse ignorieren
        if adv and (c == car_class or c == road_class):
            continue

        tp = np.sum((seg_all == c) & (gt_all == c) & valid_mask)
        union = np.sum(((seg_all == c) | (gt_all == c)) & valid_mask)

        seg_iu[c, 0] = tp
        seg_iu[c, 1] = union

    # --- mIoU ---
    iou_all = np.sum([seg_iu[c, 0] / seg_iu[c, 1]
                     for c in range(num_classes)
                     if seg_iu[c, 1] > 0 and not (adv and (c == car_class or c == road_class))])
    counter_c = np.sum([seg_iu[c, 1] > 0 and not (adv and (c == car_class or c == road_class))
                        for c in range(num_classes)])
    mIoU = iou_all / counter_c if counter_c > 0 else 0.0

    # --- PA ---
    tp_all = np.sum([seg_iu[c, 0] for c in range(num_classes)
                     if not (adv and (c == car_class or c == road_class))])
    pix_all = np.sum([np.sum(gt_all == c) for c in range(num_classes)
                      if not (adv and (c == car_class or c == road_class))])
    PA = tp_all / pix_all if pix_all > 0 else 0.0

    return mIoU, PA



def save_results(save_path,adv,miou,accuracy,asr=None):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path + '.txt', 'w') as f:
        f.write(f"(adversarial = {adv})\n")
        f.write(f"mIoU: {miou:.6f}\n")
        f.write(f"Accuracy: {accuracy:.6f}\n")
        if adv:
            f.write(f"ASR (car→road): {asr:.6f}\n")



def compute_metrics(prob_dir, gt_root,adv=False,save_path=None ):
    num_classes = 19
    car_class = 13
    road_class = 0

    gt_map=load_ground_truth(gt_root)
    seg_all, gt_all=load_predictions(prob_dir,gt_map)


    asr = None
    if adv :
        asr,gt_all =compute_asr(car_class,road_class,seg_all,gt_all)



    mIoU, accuracy = compute_miou_accuracy( seg_all, gt_all, num_classes, adv=adv, car_class=car_class,road_class=road_class)


    print(f"(adversarial = {adv})")
    print('mIoU:', mIoU)
    print('Accuracy:', accuracy)

    if adv:
        print('ASR:', asr)

    if save_path:
       save_results(save_path,adv, mIoU, accuracy, asr)





if __name__ == "__main__":


