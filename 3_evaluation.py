import sys
import time
import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

def evaluer_pipeline(nom_modele, video_path, nb_trames=100):
    print(f"\n--- Évaluation {nom_modele} + DeepSORT ({nb_trames} trames) ---")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Erreur vidéo: {video_path}")
        return None

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    if nom_modele == "YOLOv8":
        detector = YOLO("yolov8n.pt")
        detector.to(device)
    else:
        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        coco_classes = weights.meta["categories"]
        detector = maskrcnn_resnet50_fpn(weights=weights).to(device)
        detector.eval()

    tracker = DeepSort(max_age=30, n_init=3, embedder="mobilenet", bgr=True)

    latences_det = []
    latences_track = []
    fps_list = []
    unique_ids = set()
    nb_detections = []

    frame_idx = 0
    t_start = time.time()

    while cap.isOpened() and frame_idx < nb_trames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        t_frame0 = time.time()

        # 1. Temps de détection
        t_d0 = time.time()
        detections = []
        detection_masks = []

        if nom_modele == "YOLOv8":
            results = detector.predict(source=frame, conf=0.4, device=device, verbose=False)[0]
            for box in results.boxes:
                cls_name = detector.names[int(box.cls[0].item())]
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                detections.append(([float(x1), float(y1), float(x2 - x1), float(y2 - y1)], conf, cls_name))
        else:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor = torchvision.transforms.functional.to_tensor(frame_rgb).to(device)
            with torch.no_grad():
                preds = detector([tensor])[0]
            boxes = preds["boxes"].cpu().numpy()
            scores = preds["scores"].cpu().numpy()
            labels = preds["labels"].cpu().numpy()
            masks = preds["masks"].cpu().numpy()

            for i in range(len(scores)):
                if float(scores[i]) < 0.5:
                    continue
                cls_name = coco_classes[labels[i]] if labels[i] < len(coco_classes) else f"cls_{labels[i]}"
                x1, y1, x2, y2 = boxes[i]
                mask_bool = masks[i, 0] > 0.5
                detections.append(([float(x1), float(y1), float(x2 - x1), float(y2 - y1)], float(scores[i]), cls_name))
                detection_masks.append(mask_bool)

        t_d1 = time.time()
        latences_det.append((t_d1 - t_d0) * 1000)
        nb_detections.append(len(detections))

        # 2. Temps de suivi DeepSORT
        t_t0 = time.time()
        if nom_modele == "Mask R-CNN":
            tracks = tracker.update_tracks(
                detections,
                frame=frame,
                others=detection_masks,
                instance_masks=detection_masks if len(detection_masks) > 0 else None
            )
        else:
            tracks = tracker.update_tracks(detections, frame=frame)
        t_t1 = time.time()
        latences_track.append((t_t1 - t_t0) * 1000)

        for track in tracks:
            if track.is_confirmed():
                unique_ids.add(track.track_id)

        t_frame1 = time.time()
        fps_list.append(1.0 / max(1e-4, t_frame1 - t_frame0))

    cap.release()
    total_time = time.time() - t_start

    return {
        "modele": nom_modele,
        "trames": frame_idx,
        "temps_total_s": total_time,
        "fps_moyen": np.mean(fps_list),
        "latence_detection_ms": np.mean(latences_det),
        "latence_suivi_ms": np.mean(latences_track),
        "detections_moy_par_trame": np.mean(nb_detections),
        "ids_uniques": len(unique_ids)
    }

def main():
    video = sys.argv[1] if len(sys.argv) > 1 else "Séance 6/videos/vtest.avi"
    nb_trames = int(sys.argv[2]) if len(sys.argv) > 2 else 100

    print("=" * 65)
    print(f"ÉVALUATION COMPARATIVE DES DEUX VERSIONS DE DEEPSORT")
    print(f"Vidéo testée : {video} ({nb_trames} trames)")
    print("=" * 65)

    res_yolo = evaluer_pipeline("YOLOv8", video, nb_trames)
    res_mrcnn = evaluer_pipeline("Mask R-CNN", video, nb_trames)

    print("\n" + "=" * 65)
    print("RÉSULTATS COMPARATIFS : VITESSE ET PRÉCISION")
    print("=" * 65)
    print(f"{'Métrique':<32} | {'YOLOv8 + DeepSORT':<16} | {'Mask R-CNN + DeepSORT':<16}")
    print("-" * 70)
    print(f"{'FPS Moyen (Vitesse)':<32} | {res_yolo['fps_moyen']:<16.2f} | {res_mrcnn['fps_moyen']:<16.2f}")
    print(f"{'Latence Détecteur (ms)':<32} | {res_yolo['latence_detection_ms']:<16.2f} | {res_mrcnn['latence_detection_ms']:<16.2f}")
    print(f"{'Latence DeepSORT (ms)':<32} | {res_yolo['latence_suivi_ms']:<16.2f} | {res_mrcnn['latence_suivi_ms']:<16.2f}")
    print(f"{'Détections moy. par image':<32} | {res_yolo['detections_moy_par_trame']:<16.2f} | {res_mrcnn['detections_moy_par_trame']:<16.2f}")
    print(f"{'Nombre total d\'IDs uniques':<32} | {res_yolo['ids_uniques']:<16} | {res_mrcnn['ids_uniques']:<16}")
    print(f"{'Type de sortie':<32} | {'Boîtes 2D':<16} | {'Masques Pixels':<16}")
    print("=" * 65)

if __name__ == "__main__":
    main()

