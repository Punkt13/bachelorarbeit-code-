import os
import numpy as np
from PIL import Image, ImageDraw
import pandas as pd
import glob
import sys
import matplotlib.pyplot as plt
from scipy.special import softmax
import seaborn as sns
from scipy.stats import entropy
import pickle
from prepare_dataset import load_cityscapes_dataset
from dataset import load_all_items
from sklearn.model_selection import train_test_split
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

def norm_entropy(probs,num_classes):
    output = - (1/np.log(num_classes))* np.sum( probs * np.log(probs+1e-10), axis=0)
    return output

def variation_ratio(probs):
    output = np.ones((probs.shape[1],probs.shape[2]))
    return output - np.sort(probs, axis=0)[-1,:,:]

def probdist(probs):
    output = np.ones((probs.shape[1],probs.shape[2]))
    return output - np.sort(probs, axis=0)[-1,:,:] + np.sort(probs, axis=0)[-2,:,:]


def create_trapezoid_mask(probs,label, top_width_ratio=0.6, bottom_width_ratio=1.0, height_ratio=0.7):
    H=probs.shape[1]
    W=probs.shape[2]
    mask = np.zeros((H, W), dtype=bool)

    # y-Koordinaten obere und untere Linie des Trapezes
    top_y = H - int(H * height_ratio)
    bottom_y = H - 1  # letzte Reihe

    # Breiten in Pixel
    top_width = int(W * top_width_ratio)
    bottom_width = int(W * bottom_width_ratio)

    # x-Koordinaten der Trapez-Ecken
    top_x1 = (W - top_width) / 2
    top_x2 = top_x1 + top_width
    bottom_x1 = (W - bottom_width) / 2
    bottom_x2 = bottom_x1 + bottom_width

    # Erstelle ein Koordinatengitter
    ys, xs = np.indices((H, W))

    # Berechne lineare Grenzen links und rechts (geradengleichungen)
    left_line = bottom_x1 + (top_x1 - bottom_x1) * (bottom_y - ys) / (bottom_y - top_y)
    right_line = bottom_x2 + (top_x2 - bottom_x2) * (bottom_y - ys) / (bottom_y - top_y)

    # Pixels liegen innerhalb, wenn xs zwischen den Linien liegen UND ys zwischen top_y und bottom_y
    mask = (ys >= top_y) & (ys <= bottom_y) & (xs >= left_line) & (xs <= right_line)

    valid_mask = (label != 255) & mask
    return valid_mask

def comp_features_per_img(item, save_dir):
    num_classes= 19


    image_path_clean = item[0]
    image_path_trigger = item[1]
    label_path = item[2]
    probs_path = item[3]
    probs_adv_path = item[4] if len(item) > 4 and item[4] != "" else None

    basename = os.path.basename(probs_path).replace('.npy', '')

    label = np.array(Image.open(label_path))

    for mode, probs_path_use in [("clean", probs_path), ("adv", probs_adv_path)]:
        if mode == "adv" and not probs_adv_path:
            continue  # Kein adversarial sample vorhanden

        save_path = os.path.join(save_dir, f'features_{basename}_{mode}.p')


        print(f"Processing: {basename}, mode={mode}")

        features = { 'name': [basename], 'mE': list([]), 'mV': list([]), 'mM': list([]),'half_mE': list([]), 'half_mV': list([]), 'half_mM': list([]),'trapezoid_mE': list([]),'trapezoid_mV': list([]),'trapezoid_mM': list([]) }
        for c in range(num_classes):
            features[f'{c}_mE'] = list([])
            features[f'{c}_mV'] = list([])
            features[f'{c}_mM'] = list([])

        probs= np.load(probs_path_use)
        seg = np.argmax(probs, axis=0)
        seg[label == 255] = 255  # ignore index

        entropy_map = norm_entropy(probs, num_classes)
        variation_map = variation_ratio(probs)
        margin_map = probdist(probs)

         # Entropy / Variation Ratio / ProbDist
        features['mE'].append(np.mean(entropy_map[label != 255]))
        features['mV'].append(np.mean(variation_map[label != 255]))
        features['mM'].append(np.mean(margin_map[label != 255]))



        height = probs.shape[1]
        lower_half_mask = np.zeros_like(label, dtype=bool)
        lower_half_mask[height//2:, :] = True
        valid_mask = (label != 255) & lower_half_mask


        features['half_mE'].append(np.mean(entropy_map[valid_mask]))
        features['half_mV'].append(np.mean(variation_map[valid_mask]))
        features['half_mM'].append(np.mean(margin_map[valid_mask]))



        valid_mask_trapezoid=create_trapezoid_mask(probs,label)
        features['trapezoid_mE'].append(np.mean(entropy_map[valid_mask_trapezoid]))
        features['trapezoid_mV'].append(np.mean(variation_map[valid_mask_trapezoid]))
        features['trapezoid_mM'].append(np.mean(margin_map[valid_mask_trapezoid]))


        for c in range(num_classes):
            mask = (seg == c) & (label != 255)
            if np.sum(mask) > 0:
                features[f'{c}_mE'] = [np.mean(entropy_map[mask])]
                features[f'{c}_mV'] = [np.mean(variation_map[mask])]
                features[f'{c}_mM'] = [np.mean(margin_map[mask])]
            else:
                features[f'{c}_mE'] = [0.0]
                features[f'{c}_mV'] = [0.0]
                features[f'{c}_mM'] = [0.0]


        # Speichern
        with open(save_path, 'wb') as f:
            pickle.dump(features, f)
        print(f"Saved features to: {save_path}")




def concat_features(feature_path):

    save_path_clean = os.path.join(feature_path, 'features_all_clean.p')
    save_path_adv = os.path.join(feature_path, 'features_all_adv.p')

    if os.path.isfile(save_path_clean) and os.path.isfile(save_path_adv):
        f_clean = pickle.load(open(save_path_clean, 'rb'))
        f_adv = pickle.load(open(save_path_adv, 'rb'))
    else:
        f_clean = None
        f_adv = None

        feature_files = sorted([f for f in os.listdir(feature_path) if f.endswith('.p')])

        for i, file in enumerate(feature_files):
            file_path = os.path.join(feature_path, file)
            data = pickle.load(open(file_path, 'rb'))

            if 'clean' in file:
                if f_clean is None:
                    f_clean = {k: v.copy() for k, v in data.items()}
                else:
                    for k in f_clean:
                        f_clean[k] += data[k]
            elif 'adv' in file:
                if f_adv is None:
                    f_adv = {k: v.copy() for k, v in data.items()}
                else:
                    for k in f_adv:
                        f_adv[k] += data[k]

            sys.stdout.write(f'\tProcessed {i+1} / {len(feature_files)} files\r')
            sys.stdout.flush()

        # Speichern
        if f_clean is not None:
            pickle.dump(f_clean, open(save_path_clean, 'wb'))
            print(f"\nSaved clean features to {save_path_clean}")
        if f_adv is not None:
            pickle.dump(f_adv, open(save_path_adv, 'wb'))
            print(f"Saved adversarial features to {save_path_adv}")

    return f_clean, f_adv




def bin_class_acc(f_clean, f_adv, threshold, modus):

    correct_clean = sum(val < threshold for val in f_clean[modus])
    correct_adv = sum(val >= threshold for val in f_adv[modus])

    acc_clean = correct_clean / len(f_clean[modus])
    acc_adv = correct_adv / len(f_adv[modus])
    acc_total = (correct_clean + correct_adv) / (len(f_clean[modus]) + len(f_adv[modus]))

    return acc_total, acc_clean, acc_adv




def plot_bin_class_acc(f_clean, f_adv, modus, visual_path):
    thresholds = np.linspace(0.0, 1.0, 200)  # 200 Werte von 0 bis 1 Schritte von 0.005
    total_acc, clean_acc, adv_acc = [], [], []

    for threshold in thresholds:
        acc_total, acc_clean,acc_adv= bin_class_acc(f_clean, f_adv, threshold, modus)
        total_acc.append(acc_total)

    plt.figure(figsize=(8, 5))
    plt.xticks(np.arange(0.0, 1.01, 0.1))  # X-Achse: 0.00, 0.01, 0.02, ..., 1.00
    plt.yticks(np.arange(0.0, 1.1, 0.1))    # Y-Achse: 0.0, 0.1, ..., 1.0
    plt.plot(thresholds, total_acc, label='Accuracy', color='blue')
    plt.xlabel("Threshold")
    plt.ylabel("Classification Accuracy")
    plt.title(f"Accuracy vs Threshold ({modus})")
    plt.grid(True)
    plt.ylim(0.0, 1.05)
    plt.tight_layout()

    os.makedirs(visual_path, exist_ok=True)

    # Dateipfad
    save_file = os.path.join(visual_path, f"{modus}_threshold_accuracy.png")
    plt.savefig(save_file, dpi=400)






def plot_bin_class_acc_all(f_clean, f_adv, modus, visual_path):
    thresholds = np.linspace(0.0, 1.0, 200)
    total_acc, clean_acc, adv_acc = [], [], []

    for threshold in thresholds:
        acc_total, acc_clean, acc_adv = bin_class_acc(f_clean, f_adv, threshold, modus)
        total_acc.append(acc_total)
        clean_acc.append(acc_clean)
        adv_acc.append(acc_adv)

    plt.figure(figsize=(8, 5))
    plt.xticks(np.arange(0.0, 1.01, 0.1))
    plt.yticks(np.arange(0.0, 1.1, 0.1))

    plt.plot(thresholds, total_acc, label='Total Accuracy', color='blue')
    plt.plot(thresholds, clean_acc, label='Clean Accuracy', color='green')
    plt.plot(thresholds, adv_acc, label='Adversarial Accuracy', color='red')

    plt.xlabel("Threshold")
    plt.ylabel("Classification Accuracy")
    plt.title(f"Accuracy vs Threshold ({modus})")
    plt.grid(True)
    plt.ylim(0.0, 1.05)
    plt.legend()
    plt.tight_layout()

    os.makedirs(visual_path, exist_ok=True)
    save_file = os.path.join(visual_path, f"{modus}_threshold_accuracy_all.png")
    plt.savefig(save_file, dpi=400)

def evaluate_all_bin_class_acc(f_clean, f_adv, save_path):
    # Stelle sicher, dass das Zielverzeichnis existiert
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    thresholds = np.linspace(0.0, 1.0, 200)
    feature_names = [key for key in f_clean.keys() if key != 'name']

    with open(save_path, "w") as file:
        file.write("Feature Evaluation Report\n")
        file.write("=" * 40 + "\n\n")

        for feature in feature_names:
            acc_list = []
            for thresh in thresholds:
                acc_total, _, _ = bin_class_acc(f_clean, f_adv, thresh, feature)
                acc_list.append(acc_total)

            max_acc = np.max(acc_list)
            mean_acc = np.mean(acc_list)
            over_half = np.sum(np.array(acc_list) > 0.5)

            file.write(f"Feature: {feature}\n")
            file.write(f"  Max Accuracy:     {max_acc:.3f}\n")
            file.write(f"  Mean Accuracy:    {mean_acc:.3f}\n")
            file.write(f"  # Thresholds >0.5: {over_half} / {len(thresholds)}\n")
            file.write("-" * 40 + "\n")

    print(f"Ergebnisse gespeichert unter: {save_path}")




def visualize_feature_metrics(f_clean, f_adv, visual_path):
    os.makedirs(visual_path, exist_ok=True)

    # Cityscapes Klassen-IDs und Namen
    cityscapes_classes = {
        0: 'road', 1: 'sidewalk', 2: 'building', 3: 'wall', 4: 'fence',
        5: 'pole', 6: 'traffic light', 7: 'traffic sign', 8: 'vegetation',
        9: 'terrain', 10: 'sky', 11: 'person', 12: 'rider', 13: 'car',
        14: 'truck', 15: 'bus', 16: 'train', 17: 'motorcycle', 18: 'bicycle'
    }

    thresholds = np.linspace(0.0, 1.0, 200)

    metrics = {'mE': {}, 'mV': {}, 'mM': {}}
    for key in f_clean.keys():
        if key == 'name':
            continue
        parts = key.split('_')
        if len(parts) == 2 and parts[0].isdigit() and parts[1] in metrics:
            suffix = parts[1]
            metrics[suffix][key] = []

    for suffix in metrics:
        for feature in metrics[suffix]:
            acc_list = []
            for thresh in thresholds:
                acc_total, _, _ = bin_class_acc(f_clean, f_adv, thresh, feature)
                acc_list.append(acc_total)

            acc_array = np.array(acc_list)
            max_acc = np.max(acc_array)
            mean_acc = np.mean(acc_array)
            over_half = np.sum(acc_array > 0.5)
            metrics[suffix][feature] = [max_acc, mean_acc, over_half]

    fig, axs = plt.subplots(3, 1, figsize=(14, 15), sharex=True)
    metric_labels = ['Max Accuracy', 'Mean Accuracy', 'Thresholds > 0.5']
    bar_width = 0.25

    all_classes = sorted({int(f.split('_')[0]) for suffix in metrics for f in metrics[suffix]})
    x = np.arange(len(all_classes))

    for metric_idx in range(3):
        ax = axs[metric_idx]
        for i, suffix in enumerate(['mE', 'mV', 'mM']):
            features = sorted(metrics[suffix].keys(), key=lambda x: int(x.split('_')[0]))
            data = [metrics[suffix][f][metric_idx] for f in features]
            ax.bar(x + (i - 1) * bar_width, data, width=bar_width, label=suffix)

        ax.set_title(metric_labels[metric_idx])
        ax.set_ylabel("Wert")

        if metric_idx == 2:
            ax.set_ylim(0, len(thresholds))
        else:
            ax.set_ylim(0, 1.05)

        ax.grid(True, linestyle='--', alpha=0.5)

        if metric_idx == 2:
            ax.set_xticks(x)
            # IDs durch Cityscapes Klassennamen ersetzen
            xticklabels = [cityscapes_classes.get(cid, str(cid)) for cid in all_classes]
            ax.set_xticklabels(xticklabels, rotation=45, ha='right')
            ax.set_xlabel("Klasse")

        ax.legend()

    plt.tight_layout()
    save_file = os.path.join(visual_path, "feature_metrics_combined.png")
    plt.savefig(save_file)
    plt.close(fig)

def bin_class_sum(f_clean,f_adv,threshold,modus):
    correct_clean = sum(val < threshold for val in f_clean[modus])
    correct_adv = sum(val >= threshold for val in f_adv[modus])

    correct_total = correct_clean + correct_adv
    return correct_total, correct_clean, correct_adv


def plot_bin_class_sum(f_clean, f_adv, modus, visual_path):
    thresholds = np.linspace(0.0, 1.0, 200)
    all_correct, clean_correct, adv_correct =  [], [], []

    total = len(f_clean[modus]) + len(f_adv[modus])

    for threshold in thresholds:
        correct_all,correct_clean, correct_adv = bin_class_sum(f_clean, f_adv, threshold, modus)
        all_correct.append(correct_all)

    plt.figure(figsize=(8, 5))
    plt.xticks(np.arange(0.0, 1.01, 0.1))
    plt.yticks(np.arange(0, total + 50, step=max(1, total // 10)))
    plt.plot(thresholds, all_correct, label='Korrekt klassifiziert', color='blue')
    plt.xlabel("Threshold")
    plt.ylabel("Anzahl korrekt klassifizierter Beispiele")
    plt.title(f"Anzahl vs. Threshold ({modus})")
    plt.grid(True)
    plt.ylim(0, total + 10)
    plt.tight_layout()

    os.makedirs(visual_path, exist_ok=True)

    save_file = os.path.join(visual_path, f"{modus}_threshold_sum.png")
    plt.savefig(save_file, dpi=400)






def plot_bin_class_sum_all(f_clean, f_adv, modus, visual_path):
    thresholds = np.linspace(0.0, 1.0, 200)
    all_correct, clean_correct, adv_correct =  [], [], []
    max_sum=0
    max_th=0
    total = len(f_clean[modus]) + len(f_adv[modus])

    for threshold in thresholds:
        correct_all,correct_clean, correct_adv = bin_class_sum(f_clean, f_adv, threshold, modus)
        all_correct.append(correct_all)
        clean_correct.append(correct_clean)
        adv_correct.append(correct_adv)
        if correct_all> max_sum:
            max_sum = correct_all
            max_th=threshold

    print(f" Maximale Summe bei th={max_th:.3f}")
    plt.figure(figsize=(8, 5))
    plt.xticks(np.arange(0.0, 1.01, 0.1))
    plt.yticks(np.arange(0, total + 50, step=max(1, total // 10)))

    plt.plot(thresholds, all_correct, label='Total Correct', color='blue')
    plt.plot(thresholds, clean_correct, label='Clean Correct', color='green')
    plt.plot(thresholds, adv_correct, label='Adversarial Correct', color='red')

    plt.xlabel("Threshold")
    plt.ylabel("Korrekt klassifizierte Anzahl")
    plt.title(f"Correctly Classified vs Threshold ({modus})")
    plt.grid(True)
    plt.ylim(0, total + 10)
    plt.legend()
    plt.tight_layout()

    os.makedirs(visual_path, exist_ok=True)
    save_file = os.path.join(visual_path, f"{modus}_threshold_sum_all.png")
    plt.savefig(save_file, dpi=400)

def plot_features(f_clean, f_adv,visual_path):
    os.makedirs(visual_path, exist_ok=True)
    status = ['clean'] * len(f_clean['mE']) + ['adversarial'] * len(f_adv['mE'])
    features_all = {'status': status}
    for key in f_clean.keys():
        features_all[key] = f_clean[key] + f_adv[key]

    pd.options.display.float_format = '{:,.5f}'.format
    df_full = pd.DataFrame( data=features_all )
    df_full = df_full.drop(['name'], axis=1)

    print('visualize histo')
    for key in df_full.drop(['status'], axis=1).keys():
        plot_histo(df_full, key,visual_path)




def plot_vio(df_full, key,visual_path):
    f, ax = plt.subplots(figsize=(7,4))
    plt.clf()
    ax = sns.violinplot(x='status', y=key, hue='status', data=df_full, palette='Set3', legend=False)
    plt.xlabel('')
    plt.ylabel(key)
    plt.tight_layout()
    plt.savefig(visual_path + 'vios_' + key + '.png', dpi=400, bbox_inches='tight')
    plt.close()





def plot_histo(df_full,key,visual_path):
    f, ax = plt.subplots(figsize=(7,4))
    plt.clf()
    sns.histplot(data=df_full, x=key, hue='status', element='step', stat='count', common_norm=False, palette='Set2', bins=50)
    plt.xlabel('')
    plt.ylabel(key)
    plt.tight_layout()
    plt.savefig(visual_path + 'histo_' + key + '.png', dpi=400, bbox_inches='tight')
    plt.close()









def process_all_items(dataset_items, save_dir):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for item in dataset_items:
        comp_features_per_img(item, save_dir)







def need_softmax(dataset_items, tolerance=1e-5):
    for idx, item in enumerate(dataset_items):
        check_clean, check_adv = probs_sum_up(item)

        if (check_clean is not None and check_clean > tolerance) or \
           (check_adv is not None and check_adv > tolerance):
            print(f"[{idx+1}] Softmax nötig für: {os.path.basename(item[3])} mit dem wert {check_clean} und {check_adv}")


def probs_sum_up(item):
    probs_path = item[3]
    probs_adv_path = item[4] if len(item) > 4 and item[4] != "" else None

    probs = np.load(probs_path)
    pixel_sums = np.sum(probs, axis=0)  # shape: (H, W)
    max_deviation_clean = np.max(np.abs(pixel_sums - 1.0))
    check= max_deviation_clean

    check_adv = None
    if probs_adv_path:
        probs_adv = np.load(probs_adv_path)
        pixel_sums_adv = np.sum(probs_adv, axis=0)
        max_deviation_adv = np.max(np.abs(pixel_sums_adv - 1.0))
        check_adv = max_deviation_adv

    return check, check_adv


def metrics_to_nparray(metrics, names):

    I = range(len(metrics['mE']))
    M = np.asarray( [ np.asarray(metrics[ m ])[I] for m in names ] )
    M = np.squeeze(M.T)
    return M


def metrics_to_dataset(f_clean, f_adv):
    X_names = sorted([m for m in f_clean.keys() if m != 'name'])
    Xa_clean = metrics_to_nparray(f_clean, X_names)
    Xa_adv = metrics_to_nparray(f_adv, X_names)

    assert not np.any(np.isnan(Xa_clean)) and not np.any(np.isinf(Xa_clean)), "NaN/Inf in clean data"
    assert not np.any(np.isnan(Xa_adv)) and not np.any(np.isinf(Xa_adv)), "NaN/Inf in adv data"

    Xa = np.concatenate((Xa_clean, Xa_adv), axis=0)
    ya = np.concatenate((
        np.zeros(Xa_clean.shape[0]),
        np.ones(Xa_adv.shape[0])
    ), axis=0)
    return Xa_clean, Xa_adv, ya, X_names


def sample_clean_split(f_clean, f_adv, n_train=50, seed=42):
    X_clean, X_adv, _, _ = metrics_to_dataset(f_clean, f_adv)

    np.random.seed(seed)
    idx = np.random.permutation(len(X_clean))

    train_idx = idx[:n_train]
    test_clean_idx = idx[n_train:]

    X_train = X_clean[train_idx]
    X_test_clean = X_clean[test_clean_idx]

    adv_mask = np.ones(len(X_adv), dtype=bool)
    adv_mask[train_idx] = False
    X_adv_test = X_adv[adv_mask]

    X_test = np.concatenate([X_test_clean, X_adv_test], axis=0)

    y_test = np.concatenate([
        np.zeros(len(X_test_clean)),
        np.ones(len(X_adv_test))
    ])

    return X_train, X_test, y_test


def train_model(X_train):
    ocsvm = OneClassSVM(kernel='rbf', nu=0.5 ,gamma='auto')
    ocsvm.fit(X_train)

    isof = IsolationForest(contamination=0.5, random_state=42)
    isof.fit(X_train)

    return ocsvm, isof

def calculate_acc_model(X_train, X_test, y_test):
    ocsvm, isof = train_model(X_train)

    # OCSVM Vorhersage
    y_pred_ocsvm = ocsvm.predict(X_test)
    y_pred_ocsvm = np.where(y_pred_ocsvm == 1, 0, 1)  # wandelt vorhersage 1 inlier wird auf 0 gemapt und -1 outlier auf 1
    acc_ocsvm = accuracy_score(y_test, y_pred_ocsvm)



    # IsolationForest Vorhersage
    y_pred_isof = isof.predict(X_test)
    y_pred_isof = np.where(y_pred_isof == 1, 0, 1) # wandelt vorhersage von -1 und 1 in 0,1 um
    acc_isof = accuracy_score(y_test, y_pred_isof)


    return acc_ocsvm, acc_isof

def run_models(f_clean, f_adv, train_sizes=range(50, 151, 10), seed=42):
    results = []

    for n_train in train_sizes:
        # Daten splitten
        X_train, X_test, y_test = sample_clean_split(f_clean, f_adv, n_train=n_train, seed=seed)

        # Modelle trainieren und Accuracy berechnen
        acc_ocsvm, acc_isof = calculate_acc_model(X_train, X_test, y_test)

        # Ergebnisse speichern
        results.append({
            'n_train': n_train,
            'acc_ocsvm': acc_ocsvm,
            'acc_isof': acc_isof
        })
        print(f"Train size: {n_train}, OCSVM Acc: {acc_ocsvm:.3f}, IsolationForest Acc: {acc_isof:.3f}")


def cluster_analysis(f_clean, f_adv,visual_path, n_runs=10, random_state=42, plot_tsne=True):

    Xa_clean, Xa_adv, y_true, feature_names = metrics_to_dataset(f_clean, f_adv)
    X_all = np.concatenate([Xa_clean, Xa_adv], axis=0)

    # t-SNE für Visualisierung
    tsne = TSNE(n_components=2, random_state=random_state)
    X_plot = tsne.fit_transform(X_all)

    accuracies = []
    cluster_labels_all = []

    for i in range(n_runs):
        kmeans = KMeans(n_clusters=2, random_state=random_state + i)
        cluster_labels = kmeans.fit_predict(X_all)

        # Clusterlabels an Ground-Truth angleichen (invertieren falls nötig)
        acc1 = accuracy_score(y_true, cluster_labels)
        acc2 = accuracy_score(y_true, 1 - cluster_labels)
        if acc2 > acc1:
            cluster_labels = 1 - cluster_labels
            acc = acc2
        else:
            acc = acc1

        accuracies.append(acc)
        cluster_labels_all.append(cluster_labels)

    # Bester Durchgang bestimmen
    max_idx = int(np.argmax(accuracies))
    best_labels = cluster_labels_all[max_idx]
    max_acc = accuracies[max_idx]
    mean_acc = np.mean(accuracies)

    print(f"Clusteranalyse Ergebnisse: max_acc={max_acc:.3f}, mean_acc={mean_acc:.3f}")

    # Plot
    if plot_tsne:
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        # Farben für 0 und 1
        cmap = 'coolwarm'

        # Plot 1: Ground Truth
        ax = axes[0]
        scatter = ax.scatter(
            X_plot[:, 0], X_plot[:, 1],
            c=y_true, cmap=cmap,
            s=70, alpha=0.8, edgecolor='k', linewidth=0.5
        )
        handles, _ = scatter.legend_elements()
        labels = ['Clean', 'Adversarial']
        ax.legend(handles, labels, title="Ground Truth", fontsize=9)
        ax.set_title("Ground Truth")
        ax.set_xlabel("t-SNE Dimension 1")
        ax.set_ylabel("t-SNE Dimension 2")
        ax.grid(True, linestyle='--', alpha=0.4)

        # Plot 2: Beste KMeans-Vorhersage
        ax = axes[1]
        scatter = ax.scatter(
            X_plot[:, 0], X_plot[:, 1],
            c=best_labels, cmap=cmap,
            s=70, alpha=0.8, edgecolor='k', linewidth=0.5
        )
        handles, _ = scatter.legend_elements()
        labels = ['Clean', 'Adversarial']
        ax.legend(handles, labels, title=f"Beste KMeans-Vorhersage\nAcc={max_acc:.3f}", fontsize=9)
        ax.set_title(f"Beste KMeans-Vorhersage")
        ax.set_xlabel("t-SNE Dimension 1")
        ax.set_ylabel("t-SNE Dimension 2")
        ax.grid(True, linestyle='--', alpha=0.4)

        plt.tight_layout()
        directory = os.path.dirname(visual_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

        plt.savefig(visual_path, dpi=150)
        plt.close()
    return max_acc, mean_acc, X_plot, y_true

def compute_combined_score(features):
    feature_keys = [k for k in features.keys() if k != 'name']
    n_features = len(feature_keys)

    scores = []
    for i in range(len(features['name'])):
        val_sum = sum(features[k][i] for k in feature_keys)
        scores.append(val_sum / n_features)
    return np.array(scores)


def evaluate_combined_score(f_clean, f_adv, save_path, n_thresholds=200):
    scores_clean = compute_combined_score(f_clean)
    scores_adv = compute_combined_score(f_adv)


    thresholds = np.linspace(0, 1, n_thresholds)


    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    acc_list = []
    for thresh in thresholds:
        correct_clean = np.sum(scores_clean < thresh)
        correct_adv = np.sum(scores_adv >= thresh)
        acc_total = (correct_clean + correct_adv) / (len(scores_clean) + len(scores_adv))
        acc_list.append(acc_total)

    max_acc = np.max(acc_list)
    mean_acc = np.mean(acc_list)
    over_half = np.sum(np.array(acc_list) > 0.5)

    # Ergebnisse speichern
    with open(save_path, "w") as file:
        file.write("Combined Score Evaluation Report\n")
        file.write("="*40 + "\n")
        file.write(f"Max Accuracy: {max_acc:.3f}\n")
        file.write(f"Mean Accuracy: {mean_acc:.3f}\n")
        file.write(f"# Thresholds >0.5: {over_half} / {len(thresholds)}\n")

    return max_acc, mean_acc, thresholds, acc_list

if __name__ == "__main__":




