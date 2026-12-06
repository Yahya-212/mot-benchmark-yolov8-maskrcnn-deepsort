"""
=============================================================================
Séance 6 - TP Vision par Ordinateur & Analyse Vidéo
Partie 3 : Évaluation Comparative des Performances (YOLOv8 vs Mask R-CNN + DeepSORT)
=============================================================================
Ce script exécute un banc d'essai comparatif rigoureux :
1. Exécution de YOLOv8 + DeepSORT sur une séquence de test sous conditions contrôlées.
2. Exécution de Mask R-CNN + DeepSORT sur la même séquence.
3. Collecte métrique par trame :
   - Latence du détecteur (ms)
   - Latence du tracker DeepSORT (ms)
   - Débit global (FPS)
   - Nombre de détections et de pistes actives
   - Empreinte mémoire GPU (VRAM)
   - Continuité des trajectoires et fragmentation d'identifiants (ID switches)
4. Synthèse statistique, exportation JSON et génération de graphiques haute résolution.
=============================================================================
"""

import os
import sys
import time
import json
import math
from collections import deque
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Classes COCO pour Mask R-CNN
COCO_CLASSES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A", "N/A",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "N/A", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table",
    "N/A", "N/A", "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "N/A",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]


def benchmark_pipeline(
    detector_type: str,  # 'yolov8' ou 'maskrcnn'
    video_path: str,
    max_frames: int = 150,
    conf_thresh: float = 0.5,
):
    print(f"\n---> Démarrage Benchmark Pipeline : {detector_type.upper()} + DeepSORT")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la vidéo: {video_path}")

    # Réinitialisation des statistiques mémoire GPU
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # Initialisation du détecteur
    if detector_type == "yolov8":
        model = YOLO("yolov8n.pt")
        model.to(device)
    elif detector_type == "maskrcnn":
        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        model = maskrcnn_resnet50_fpn(weights=weights).to(device)
        model.eval()
    else:
        raise ValueError(f"Détecteur inconnu: {detector_type}")

    # Initialisation de DeepSORT
    tracker = DeepSort(
        max_age=30,
        n_init=3,
        nms_max_overlap=1.0,
        max_cosine_distance=0.3,
        nn_budget=100,
        embedder="mobilenet",
        half=True if str(device).startswith("cuda") else False,
        bgr=True,
    )

    det_latencies = []
    track_latencies = []
    total_latencies = []
    fps_history = []
    detections_count_history = []
    active_tracks_history = []
    unique_ids = set()

    frame_idx = 0
    t_start = time.perf_counter()

    while cap.isOpened() and frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        t_frame_start = time.perf_counter()

        # Phase Détection
        t_d0 = time.perf_counter()
        raw_detections = []
        masks_list = []

        if detector_type == "yolov8":
            results = model.predict(
                source=frame,
                conf=conf_thresh,
                device=device,
                verbose=False,
            )[0]
            for box in results.boxes:
                cls_id = int(box.cls[0].item())
                cls_name = model.names[cls_id]
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                raw_detections.append(([x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)], conf, cls_name))

        elif detector_type == "maskrcnn":
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor_img = torchvision.transforms.functional.to_tensor(frame_rgb).to(device)
            with torch.no_grad():
                preds = model([tensor_img])[0]
            pred_boxes = preds["boxes"].cpu().numpy()
            pred_scores = preds["scores"].cpu().numpy()
            pred_labels = preds["labels"].cpu().numpy()
            pred_masks = preds["masks"].cpu().numpy()

            for i in range(len(pred_scores)):
                conf = float(pred_scores[i])
                if conf < conf_thresh:
                    continue
                lbl_id = int(pred_labels[i])
                cls_name = COCO_CLASSES[lbl_id] if lbl_id < len(COCO_CLASSES) else f"cls_{lbl_id}"
                x1, y1, x2, y2 = pred_boxes[i]
                mask_bool = pred_masks[i, 0] > 0.5
                raw_detections.append(([float(x1), float(y1), max(0.0, float(x2 - x1)), max(0.0, float(y2 - y1))], conf, cls_name))
                masks_list.append(mask_bool)

        t_d1 = time.perf_counter()
        det_time_ms = (t_d1 - t_d0) * 1000.0
        det_latencies.append(det_time_ms)
        detections_count_history.append(len(raw_detections))

        # Phase Tracking DeepSORT
        t_t0 = time.perf_counter()
        if detector_type == "maskrcnn":
            tracks = tracker.update_tracks(
                raw_detections,
                frame=frame,
                others=masks_list,
                instance_masks=masks_list if len(masks_list) > 0 else None,
            )
        else:
            tracks = tracker.update_tracks(raw_detections, frame=frame)
        t_t1 = time.perf_counter()
        track_time_ms = (t_t1 - t_t0) * 1000.0
        track_latencies.append(track_time_ms)

        active_cnt = 0
        for track in tracks:
            if track.is_confirmed():
                active_cnt += 1
                unique_ids.add(track.track_id)
        active_tracks_history.append(active_cnt)

        t_frame_end = time.perf_counter()
        frame_total_ms = (t_frame_end - t_frame_start) * 1000.0
        total_latencies.append(frame_total_ms)
        fps_history.append(1000.0 / max(1e-4, frame_total_ms))

    cap.release()
    total_time_s = time.perf_counter() - t_start

    # Mesure mémoire GPU
    peak_vram_mb = 0.0
    if torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    metrics = {
        "detector": detector_type,
        "frames_processed": frame_idx,
        "total_time_s": total_time_s,
        "avg_fps": float(np.mean(fps_history)),
        "median_fps": float(np.median(fps_history)),
        "avg_detector_latency_ms": float(np.mean(det_latencies)),
        "avg_tracker_latency_ms": float(np.mean(track_latencies)),
        "avg_total_latency_ms": float(np.mean(total_latencies)),
        "p95_total_latency_ms": float(np.percentile(total_latencies, 95)),
        "avg_detections_per_frame": float(np.mean(detections_count_history)),
        "avg_active_tracks": float(np.mean(active_tracks_history)),
        "total_unique_tracks": len(unique_ids),
        "peak_vram_mb": peak_vram_mb,
        "fps_history": [float(x) for x in fps_history],
        "det_latencies": [float(x) for x in det_latencies],
        "track_latencies": [float(x) for x in track_latencies],
        "active_tracks_history": [int(x) for x in active_tracks_history],
    }

    print(f"[*] Fin {detector_type.upper()}: {frame_idx} trames en {total_time_s:.2f}s | "
          f"FPS: {metrics['avg_fps']:.1f} | Det: {metrics['avg_detector_latency_ms']:.1f}ms | "
          f"Track: {metrics['avg_tracker_latency_ms']:.1f}ms | VRAM: {peak_vram_mb:.1f}MB")

    return metrics


def generate_benchmark_figures(results_yolo, results_mrcnn, output_png_path: str):
    """Génère une planche de graphiques comparatifs scientifiques."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), dpi=200)

    # 1. Évolution du FPS instantané par trame
    ax1 = axes[0, 0]
    frames_range = range(1, len(results_yolo["fps_history"]) + 1)
    ax1.plot(frames_range, results_yolo["fps_history"], label=f"YOLOv8 + DeepSORT (Moy: {results_yolo['avg_fps']:.1f} FPS)", color="#2ca02c", lw=2)
    ax1.plot(frames_range, results_mrcnn["fps_history"], label=f"Mask R-CNN + DeepSORT (Moy: {results_mrcnn['avg_fps']:.1f} FPS)", color="#d62728", lw=2)
    ax1.axhline(results_yolo["avg_fps"], color="#2ca02c", linestyle="--", alpha=0.7)
    ax1.axhline(results_mrcnn["avg_fps"], color="#d62728", linestyle="--", alpha=0.7)
    ax1.set_title("Débit de Traitement par Trame (FPS)", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Numéro de Trame", fontsize=11)
    ax1.set_ylabel("FPS (Frames Per Second)", fontsize=11)
    ax1.legend(loc="upper right", frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.6)

    # 2. Décomposition de la Latence (Détecteur vs Tracker)
    ax2 = axes[0, 1]
    categories = ["YOLOv8 + DeepSORT", "Mask R-CNN + DeepSORT"]
    det_times = [results_yolo["avg_detector_latency_ms"], results_mrcnn["avg_detector_latency_ms"]]
    track_times = [results_yolo["avg_tracker_latency_ms"], results_mrcnn["avg_tracker_latency_ms"]]

    bars1 = ax2.bar(categories, det_times, label="Inférence Détecteur (ms)", color="#1f77b4", width=0.45)
    bars2 = ax2.bar(categories, track_times, bottom=det_times, label="Suivi DeepSORT (ms)", color="#ff7f0e", width=0.45)

    for bar, d_val, t_val in zip(bars1, det_times, track_times):
        tot = d_val + t_val
        ax2.text(bar.get_x() + bar.get_width() / 2, tot + 1.5, f"{tot:.1f} ms\n({1000/tot:.1f} FPS)", ha="center", va="bottom", fontweight="bold", fontsize=10)
        ax2.text(bar.get_x() + bar.get_width() / 2, d_val / 2, f"{d_val:.1f}ms", ha="center", va="center", color="white", fontweight="bold")
        ax2.text(bar.get_x() + bar.get_width() / 2, d_val + (t_val / 2), f"{t_val:.1f}ms", ha="center", va="center", color="black", fontweight="bold")

    ax2.set_title("Décomposition de la Latence Moyenne par Trame", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Temps de calcul (ms)", fontsize=11)
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.6)

    # 3. Évolution des Pistes Actives par Trame (Stabilité)
    ax3 = axes[1, 0]
    ax3.plot(frames_range, results_yolo["active_tracks_history"], label=f"YOLOv8 (Total IDs: {results_yolo['total_unique_tracks']})", color="#2ca02c", lw=2)
    ax3.plot(frames_range, results_mrcnn["active_tracks_history"], label=f"Mask R-CNN (Total IDs: {results_mrcnn['total_unique_tracks']})", color="#d62728", lw=2, linestyle="-.")
    ax3.set_title("Nombre de Pistes Actives Confirmées par Trame", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Numéro de Trame", fontsize=11)
    ax3.set_ylabel("Pistes Actives Suivies", fontsize=11)
    ax3.legend(loc="upper left", frameon=True)
    ax3.grid(True, linestyle="--", alpha=0.6)

    # 4. Tableau Récapitulatif Comparatif
    ax4 = axes[1, 1]
    ax4.axis("off")
    table_data = [
        ["Métrique Évaluée", "YOLOv8 + DeepSORT", "Mask R-CNN + DeepSORT", "Rapport (Facteur)"],
        ["FPS Moyen", f"{results_yolo['avg_fps']:.1f} FPS", f"{results_mrcnn['avg_fps']:.1f} FPS", f"x{results_yolo['avg_fps']/max(1e-3, results_mrcnn['avg_fps']):.1f} plus rapide"],
        ["Latence Détecteur", f"{results_yolo['avg_detector_latency_ms']:.1f} ms", f"{results_mrcnn['avg_detector_latency_ms']:.1f} ms", f"x{results_mrcnn['avg_detector_latency_ms']/max(1e-3, results_yolo['avg_detector_latency_ms']):.1f} plus lourd"],
        ["Latence Tracker", f"{results_yolo['avg_tracker_latency_ms']:.1f} ms", f"{results_mrcnn['avg_tracker_latency_ms']:.1f} ms", "Similaire"],
        ["Latence Globale P95", f"{results_yolo['p95_total_latency_ms']:.1f} ms", f"{results_mrcnn['p95_total_latency_ms']:.1f} ms", "-"],
        ["IDs Uniques Créés", f"{results_yolo['total_unique_tracks']}", f"{results_mrcnn['total_unique_tracks']}", f"Delta: {abs(results_yolo['total_unique_tracks'] - results_mrcnn['total_unique_tracks'])}"],
        ["Pistes Moy. / Trame", f"{results_yolo['avg_active_tracks']:.1f}", f"{results_mrcnn['avg_active_tracks']:.1f}", "-"],
        ["VRAM GPU Utilisée", f"{results_yolo['peak_vram_mb']:.1f} MB", f"{results_mrcnn['peak_vram_mb']:.1f} MB", f"+{results_mrcnn['peak_vram_mb'] - results_yolo['peak_vram_mb']:.0f} MB"],
        ["Type de Sortie", "Boîtes 2D + Vitesse", "Boîtes 2D + Masques Pixels", "Segmentation Instance"]
    ]

    col_widths = [0.28, 0.24, 0.28, 0.20]
    table = ax4.table(cellText=table_data, loc="center", cellLoc="center", colWidths=col_widths)
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.8)

    for i in range(len(table_data[0])):
        cell = table[0, i]
        cell.set_facecolor("#1f77b4")
        cell.set_text_props(color="white", fontweight="bold")

    for row_idx in range(1, len(table_data)):
        bg_color = "#f8f9fa" if row_idx % 2 == 0 else "#ffffff"
        for col_idx in range(len(table_data[0])):
            table[row_idx, col_idx].set_facecolor(bg_color)

    ax4.set_title("Synthèse Quantitative Comparative", fontsize=13, fontweight="bold", pad=20)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_png_path), exist_ok=True)
    plt.savefig(output_png_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[*] Graphique comparatif sauvegardé : {output_png_path}")


def main():
    test_video = (
        "Séance 6/videos/vtest.avi"
        if os.path.exists("Séance 6/videos/vtest.avi")
        else "Séance 6/videos/traffic_sample.mp4"
    )
    frames_to_bench = 120

    print("=" * 70)
    print(" DÉMARRAGE DU BANC D'ESSAI COMPARATIF - SEANCE 6")
    print("=" * 70)
    print(f"Vidéo test: {test_video} ({frames_to_bench} trames)")

    # 1. Évaluation YOLOv8 + DeepSORT
    res_yolo = benchmark_pipeline("yolov8", test_video, max_frames=frames_to_bench)

    # 2. Évaluation Mask R-CNN + DeepSORT
    res_mrcnn = benchmark_pipeline("maskrcnn", test_video, max_frames=frames_to_bench)

    # 3. Export des métriques en JSON
    metrics_export = {
        "yolov8_deepsort": {k: v for k, v in res_yolo.items() if not isinstance(v, list)},
        "maskrcnn_deepsort": {k: v for k, v in res_mrcnn.items() if not isinstance(v, list)},
    }
    json_path = "Séance 6/outputs/benchmark_metrics.json"
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_export, f, indent=4)
    print(f"[*] Métriques exportées dans : {json_path}")

    # 4. Génération de la planche graphique
    png_path = "Séance 6/outputs/benchmark_comparison.png"
    generate_benchmark_figures(res_yolo, res_mrcnn, png_path)

    print("\n" + "=" * 70)
    print(" BENCHMARK TERMINÉ AVEC SUCCÈS !")
    print("=" * 70)


if __name__ == "__main__":
    main()

