import sys
import time
import cv2
import numpy as np
import torch
import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from deep_sort_realtime.deepsort_tracker import DeepSort

def get_color(track_id):
    np.random.seed(int(track_id) * 31)
    return tuple(np.random.randint(50, 255, size=3).tolist())

def process_video(video_path, output_path=None):
    # Support webcam (ex: "0") ou fichier vidéo
    source = int(video_path) if str(video_path).isdigit() else video_path
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Erreur: Impossible d'ouvrir la vidéo ou la webcam : {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Chargement du modèle Mask R-CNN sur GPU
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    coco_classes = weights.meta["categories"]
    model = maskrcnn_resnet50_fpn(weights=weights)
    model.to(device)
    model.eval()

    # Initialisation de DeepSORT optimisé GPU
    tracker = DeepSort(
        max_age=30,
        n_init=3,
        embedder="mobilenet",
        embedder_gpu=use_cuda,
        half=use_cuda,
        bgr=True
    )

    print(f"=== Mask R-CNN + DeepSORT [Temps Réel] sur {video_path} ({device}) ===")
    print("Appuyez sur 'q' dans la fenêtre vidéo pour quitter.")

    window_name = "Mask R-CNN + DeepSORT - Temps Reel"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 540)

    frame_count = 0
    t0 = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        t_frame_start = time.time()

        # 1. Détection et Segmentation avec Mask R-CNN
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torchvision.transforms.functional.to_tensor(frame_rgb).to(device)
        with torch.no_grad():
            preds = model([tensor])[0]

        boxes = preds["boxes"].cpu().numpy()
        scores = preds["scores"].cpu().numpy()
        labels = preds["labels"].cpu().numpy()
        masks = preds["masks"].cpu().numpy()

        detections = []
        detection_masks = []
        for i in range(len(scores)):
            conf = float(scores[i])
            if conf < 0.5:
                continue

            cls_name = coco_classes[labels[i]] if labels[i] < len(coco_classes) else f"cls_{labels[i]}"
            x1, y1, x2, y2 = boxes[i]
            w, h = max(0, x2 - x1), max(0, y2 - y1)
            mask_bool = masks[i, 0] > 0.5

            detections.append(([float(x1), float(y1), float(w), float(h)], conf, cls_name))
            detection_masks.append(mask_bool)

        # 2. Suivi avec DeepSORT (en associant les masques d'instances)
        tracks = tracker.update_tracks(
            detections,
            frame=frame,
            others=detection_masks,
            instance_masks=detection_masks if len(detection_masks) > 0 else None
        )

        # 3. Affichage des masques de segmentation et des pistes confirmées
        mask_overlay = np.zeros_like(frame, dtype=np.uint8)

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)
            cls_name = track.get_det_class() or "objet"
            color = get_color(track_id)

            # Application du masque de segmentation d'instance
            track_mask = track.get_det_supplementary()
            if track_mask is not None and isinstance(track_mask, np.ndarray):
                mask_overlay[track_mask] = color
                mask_uint8 = (track_mask * 255).astype(np.uint8)
                contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(frame, contours, -1, color, 2)

            # Boîte englobante
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label ID + Classe
            label = f"ID: {track_id} | {cls_name}"
            cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Fusion semi-transparente du masque de segmentation
        mask_indices = np.any(mask_overlay > 0, axis=-1)
        frame[mask_indices] = cv2.addWeighted(mask_overlay, 0.45, frame, 0.55, 0)[mask_indices]

        # Affichage du FPS temps réel sur l'image
        fps_current = 1.0 / max(1e-4, time.time() - t_frame_start)
        cv2.putText(frame, f"Mask R-CNN + DeepSORT - FPS: {fps_current:.1f}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

        # Affichage interactif en direct (temps réel)
        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Arrêt demandé par l'utilisateur.")
            break

        if out:
            out.write(frame)

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()

    total_time = time.time() - t0
    print(f"Fin: {frame_count} trames traitées en {total_time:.2f}s (FPS moyen: {frame_count/max(1e-4, total_time):.2f})")

if __name__ == "__main__":
    video_input = sys.argv[1] if len(sys.argv) > 1 else "Séance 6/videos/vtest.avi"
    video_output = sys.argv[2] if len(sys.argv) > 2 else "Séance 6/outputs/maskrcnn_output.mp4"
    process_video(video_input, video_output)
