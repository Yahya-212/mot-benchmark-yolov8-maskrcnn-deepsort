"""
=============================================================================
TP6 - Suivi Multi-Objets Optimisé : Mask R-CNN + DeepSORT
Spécialisé pour la robustesse aux occlusions sévères et aux virages brusques
=============================================================================
Améliorations majeures intégrées :
1. Gating Adaptatif (Robust Kalman Gating) :
   - Évite que la porte de Mahalanobis du filtre de Kalman ne rejette arbitrairement
     les correspondances d'apparence CNN lors d'un virage ou d'une occlusion.
   - Si la ressemblance CNN est forte (distance cosinus <= 0.32), le match visuel
     est préservé sans être écrasé par la cinématique.
2. Amortissement de Vélocité (Velocity Damping) :
   - Lorsqu'une piste est manquée (time_since_update > 0), sa vitesse linéaire
     est amortie pour éviter que la boîte ne continue tout droit dans le vide.
3. Suppression des Prédictions Fantômes (MAX_DISPLAY_MISSES = 0) :
   - Dès qu'un objet change de trajectoire ou est masqué, aucune boîte erronée
     n'est projetée dans l'ancienne direction.
4. Protection Anti-Contamination de la Galerie CNN (Occlusion Guard) :
   - Lorsque deux boîtes se chevauchent (IoU > 0.35), la mise à jour de la mémoire
     visuelle est gelée pour éviter de mélanger les apparences de deux personnes.
5. Banque de Mémoire de Ré-identification Long Terme (LongTermReIDMemory) :
   - Conserve les signatures d'apparence MobileNet de chaque identité.
   - À la réapparition après occlusion ou sortie de champ, ré-associe
     instantanément le véritable ID d'origine par similarité cosinus (> 70%).
=============================================================================
"""

import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

from torchvision.models.detection import (
    maskrcnn_resnet50_fpn,
    MaskRCNN_ResNet50_FPN_Weights,
)
from deep_sort_realtime.deepsort_tracker import DeepSort
from deep_sort_realtime.deep_sort import linear_assignment


# ============================================================
# 1. CONFIGURATION
# ============================================================

MODEL_SCORE_THRESHOLD = 0.35      # Détection robuste même sous angle difficile / virage
MASK_THRESHOLD = 0.50
MAX_DETECTIONS = 100

# Paramètres DeepSORT
MAX_AGE = 60                      # Conserve la piste jusqu'à 2 secondes d'occlusion (à 30 FPS)
N_INIT = 3                        # Nombre de confirmations avant validation
MAX_IOU_DISTANCE = 0.70
MAX_COSINE_DISTANCE = 0.40        # Tolérance cosinus augmentée pour ré-identification
NN_BUDGET = 100

# Gestion des prédictions affichées :
# 0 = N'affiche QUE les objets réellement détectés (élimine la boîte qui continue tout droit lors d'un virage)
# 1-2 = Affiche la prédiction Kalman seulement pour de très brèves micro-occlusions
MAX_DISPLAY_MISSES = 0

# Banque de mémoire Re-ID
REID_SIMILARITY_THRESHOLD = 0.70  # Seuil de similarité cosinus pour récupérer l'ID d'origine
MAX_ARCHIVE_FRAMES = 900          # Conserve les profils d'apparence jusqu'à 30 secondes
OCCLUSION_IOU_GUARD = 0.35        # Seuil d'IoU au-delà duquel on gèle la galerie d'apparence

# Modèle d'apparence
EMBEDDER = "mobilenet"

# Accélération GPU
USE_AMP = True                    # Inférence FP16 ultra-rapide
USE_TF32 = True                   # TensorFloat-32 sur RTX Ampere/Ada
DISPLAY_WIDTH = 960
DISPLAY_HEIGHT = 540

# Rendu visuel
DRAW_MASKS = True
DRAW_CONTOURS = True
MASK_ALPHA = 0.40
SHOW_FPS = True

# Classes COCO : None = toutes les classes
CLASSES = None

# Lissage temporel du FPS
FPS_ALPHA = 0.10


# ============================================================
# 2. GATING KALMAN ADAPTATIF (PATCH ROBUSTE)
# ============================================================

_orig_gate_cost_matrix = linear_assignment.gate_cost_matrix

def robust_gate_cost_matrix(
    kf,
    cost_matrix,
    tracks,
    detections,
    track_indices,
    detection_indices,
    gated_cost=linear_assignment.INFTY_COST,
    only_position=True,
):
    """
    Gating cinématique adaptatif :
    1. Si l'apparence visuelle (CNN) est très similaire (distance cosinus <= 0.32),
       la porte cinématique ne bloque JAMAIS le match.
    2. Pour les pistes en occlusion (time_since_update > 1), le seuil de Mahalanobis
       est élargi pour tolérer la décélération et le changement de direction.
    """
    if len(detection_indices) == 0:
        return cost_matrix

    measurements = np.asarray([detections[i].to_xyah() for i in detection_indices])
    gating_threshold_normal = 9.4877  # Chi-2 à 95% pour 4 ddl
    gating_threshold_occluded = 35.0  # Seuil élargi lors d'occlusion ou virage

    for row, track_idx in enumerate(track_indices):
        track = tracks[track_idx]
        thresh = gating_threshold_occluded if track.time_since_update > 1 else gating_threshold_normal
        gating_distance = kf.gating_distance(
            track.mean, track.covariance, measurements, only_position=only_position
        )

        # On n'invalide par la position que si la déviation est extrême ET que l'apparence CNN n'est pas déjà excellente
        mask = (gating_distance > thresh) & (cost_matrix[row] > 0.32)
        cost_matrix[row, mask] = gated_cost

    return cost_matrix

# Application du patch adaptatif
linear_assignment.gate_cost_matrix = robust_gate_cost_matrix


# ============================================================
# 3. BANQUE DE MÉMOIRE DE RÉ-IDENTIFICATION LONG TERME
# ============================================================

class LongTermReIDMemory:
    """
    Banque de mémoire de ré-identification :
    Maintient les signatures d'apparence MobileNet des cibles confirmées.
    Lorsqu'une cible réapparaît après une occlusion sévère ou un virage,
    elle ré-associe l'identifiant d'origine par similarité cosinus.
    """

    def __init__(self, threshold=0.70, max_archive_frames=900):
        self.threshold = threshold
        self.max_archive_frames = max_archive_frames
        self.memory = {}      # canonical_id -> {'features': deque, 'class': str, 'last_frame': int}
        self.id_mapping = {}  # raw_track_id -> canonical_id

    def match_or_register(self, raw_id, feature, class_name, frame_idx, active_canonical_ids):
        # Si cet identifiant a déjà été résolu
        if raw_id in self.id_mapping:
            return self.id_mapping[raw_id]

        if feature is None or len(self.memory) == 0:
            self.id_mapping[raw_id] = raw_id
            return raw_id

        norm_feat = feature / max(1e-6, np.linalg.norm(feature))
        best_id = None
        best_sim = -1.0

        # Recherche parmi les cibles actuellement non visibles à l'écran
        for cand_id, data in self.memory.items():
            if cand_id in active_canonical_ids:
                continue

            # Expiration temporelle
            if (frame_idx - data["last_frame"]) > self.max_archive_frames:
                continue

            # Cohérence de classe
            if data["class"] != class_name:
                continue

            # Comparaison cosinus avec la galerie de signatures de cette cible
            for ref_feat in data["features"]:
                sim = float(np.dot(norm_feat, ref_feat))
                if sim > best_sim:
                    best_sim = sim
                    best_id = cand_id

        # Si similarité suffisante -> Ré-identification réussie après occlusion / virage !
        if best_id is not None and best_sim >= self.threshold:
            print(f"[RE-ID] Cible réapparue : Piste #{raw_id} ré-associée à l'ID #{best_id} (Similarité: {best_sim*100:.1f}%)")
            self.id_mapping[raw_id] = best_id
            return best_id

        # Nouvelle entité
        self.id_mapping[raw_id] = raw_id
        return raw_id

    def update_feature(self, canonical_id, feature, class_name, frame_idx):
        if canonical_id not in self.memory:
            self.memory[canonical_id] = {
                "features": deque(maxlen=20),
                "class": class_name,
                "last_frame": frame_idx,
            }

        self.memory[canonical_id]["last_frame"] = frame_idx

        if feature is not None:
            norm_feat = feature / max(1e-6, np.linalg.norm(feature))
            self.memory[canonical_id]["features"].append(norm_feat)


# ============================================================
# 4. UTILITAIRES ET DÉTECTIONS
# ============================================================

def get_color(track_id):
    """Couleur déterministe par ID, sans altérer le générateur aléatoire global."""
    val = int(track_id) if str(track_id).isdigit() else hash(str(track_id))
    rng = np.random.default_rng(abs(val) * 31)
    return tuple(int(c) for c in rng.integers(50, 255, size=3))


def compute_mutual_ious(boxes):
    """
    Calcule la matrice d'IoU entre toutes les détections.
    Permet de détecter les occlusions mutuelles et de geler la mise à jour
    de la galerie d'apparence pour éviter la contamination visuelle.
    """
    if len(boxes) <= 1:
        return np.zeros((len(boxes), len(boxes)), dtype=np.float32)

    b = np.asarray(boxes, dtype=np.float32)
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    inter_x1 = np.maximum(x1[:, None], x1[None, :])
    inter_y1 = np.maximum(y1[:, None], y1[None, :])
    inter_x2 = np.minimum(x2[:, None], x2[None, :])
    inter_y2 = np.minimum(y2[:, None], y2[None, :])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    union = areas[:, None] + areas[None, :] - inter
    iou = np.where(union > 0, inter / np.maximum(1e-6, union), 0.0)
    np.fill_diagonal(iou, 0.0)
    return iou


def create_tracker(use_cuda):
    """Initialisation de DeepSORT optimisée pour occlusions et virages."""
    return DeepSort(
        max_age=MAX_AGE,
        n_init=N_INIT,
        max_iou_distance=MAX_IOU_DISTANCE,
        max_cosine_distance=MAX_COSINE_DISTANCE,
        nn_budget=NN_BUDGET,
        gating_only_position=True,
        embedder=EMBEDDER,
        embedder_gpu=use_cuda,
        half=use_cuda,
        bgr=True,
    )


def create_model(device):
    """Chargement de Mask R-CNN ResNet-50 FPN."""
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn(
        weights=weights,
        box_score_thresh=MODEL_SCORE_THRESHOLD,
        box_detections_per_img=MAX_DETECTIONS,
    )
    model.to(device)
    model.eval()
    return model, weights.meta["categories"]


def prepare_frame(frame, device):
    """Conversion BGR -> tenseur RGB normalisé [0, 1]."""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(np.ascontiguousarray(frame_rgb))
    tensor = tensor.permute(2, 0, 1).to(
        device=device,
        dtype=torch.float32,
        non_blocking=True,
    )
    tensor.div_(255.0)
    return tensor


def get_detections(prediction, coco_classes):
    """Extraction filtrée des détections, boîtes et masques."""
    scores = prediction["scores"]
    labels = prediction["labels"]
    boxes = prediction["boxes"]
    masks = prediction["masks"]

    keep = scores >= MODEL_SCORE_THRESHOLD

    if CLASSES is not None:
        allowed = torch.zeros_like(keep)
        for class_id in CLASSES:
            allowed |= labels == class_id
        keep &= allowed

    indices = torch.where(keep)[0]
    if indices.numel() == 0:
        return [], [], []

    indices = indices[:MAX_DETECTIONS]

    selected_boxes = boxes[indices].detach().cpu().numpy()
    selected_scores = scores[indices].detach().cpu().numpy()
    selected_labels = labels[indices].detach().cpu().numpy()
    selected_masks = (masks[indices, 0] >= MASK_THRESHOLD).detach().cpu().numpy()

    detections = []
    detection_masks = []
    xyxy_boxes = []

    for box, confidence, class_id, mask in zip(
        selected_boxes, selected_scores, selected_labels, selected_masks
    ):
        x1, y1, x2, y2 = box
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)

        if width <= 0 or height <= 0:
            continue

        class_name = (
            coco_classes[int(class_id)]
            if int(class_id) < len(coco_classes)
            else f"class_{int(class_id)}"
        )

        detections.append(([float(x1), float(y1), float(width), float(height)], float(confidence), class_name))
        detection_masks.append(np.asarray(mask, dtype=bool))
        xyxy_boxes.append([float(x1), float(y1), float(x2), float(y2)])

    return detections, detection_masks, xyxy_boxes


# ============================================================
# 5. DESSIN ET VISUALISATION DES PISTES
# ============================================================

def draw_tracks(frame, tracks, reid_memory, frame_idx, iou_matrix, detections_xyxy):
    """
    Rendu visuel propre :
    - Utilise l'ID canonique résolu par la banque de mémoire Re-ID
    - N'affiche pas les prédictions fantômes qui divergent lors d'un virage
    - Fusionne les masques de segmentation et contours
    """
    height, width = frame.shape[:2]
    mask_overlay = np.zeros_like(frame)
    mask_indices = np.zeros((height, width), dtype=bool)

    # 1. Identifier les cibles confirmées actuellement actives
    active_canonical_ids = set()
    for track in tracks:
        if track.is_confirmed() and track.time_since_update == 0:
            cid = reid_memory.id_mapping.get(track.track_id)
            if cid is not None:
                active_canonical_ids.add(cid)

    visible_tracks = []

    for track in tracks:
        if not track.is_confirmed():
            continue

        missed = track.time_since_update

        # Suppression des prédictions fantômes :
        # Évite qu'une boîte ne continue tout droit lors d'un virage
        if missed > MAX_DISPLAY_MISSES:
            continue

        feat = track.features[-1] if len(track.features) > 0 else None
        class_name = track.get_det_class() or "person"

        # Résolution de l'ID via la mémoire Re-ID
        canonical_id = reid_memory.match_or_register(
            track.track_id, feat, class_name, frame_idx, active_canonical_ids
        )

        # Protection anti-contamination :
        # Ne mettre à jour la mémoire Re-ID QUE si la détection n'est pas en occlusion sévère
        if missed == 0 and feat is not None:
            # Recherche de l'IoU maximale avec les autres détections
            track_box = track.to_ltrb()
            is_occluded = False
            if len(detections_xyxy) > 1:
                t_x1, t_y1, t_x2, t_y2 = track_box
                t_area = max(0.0, t_x2 - t_x1) * max(0.0, t_y2 - t_y1)
                for ob in detections_xyxy:
                    o_x1, o_y1, o_x2, o_y2 = ob
                    iw = max(0.0, min(t_x2, o_x2) - max(t_x1, o_x1))
                    ih = max(0.0, min(t_y2, o_y2) - max(t_y1, o_y1))
                    inter = iw * ih
                    if inter > 0 and t_area > 0:
                        union = t_area + (o_x2 - o_x1) * (o_y2 - o_y1) - inter
                        if (inter / union) > OCCLUSION_IOU_GUARD and (inter / union) < 0.98:
                            is_occluded = True
                            break

            if not is_occluded:
                reid_memory.update_feature(canonical_id, feat, class_name, frame_idx)

        color = get_color(canonical_id)

        x1, y1, x2, y2 = map(int, track.to_ltrb())
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(0, min(x2, width - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        track_mask = track.get_det_supplementary()
        if (
            DRAW_MASKS
            and missed == 0
            and isinstance(track_mask, np.ndarray)
            and track_mask.shape == (height, width)
        ):
            track_mask = track_mask.astype(bool)
            mask_overlay[track_mask] = color
            mask_indices |= track_mask
        else:
            track_mask = None

        visible_tracks.append((
            canonical_id,
            class_name,
            color,
            x1, y1, x2, y2,
            missed,
            track_mask,
        ))

    # Fusion des masques semi-transparents
    if DRAW_MASKS and np.any(mask_indices):
        blended = cv2.addWeighted(frame, 1.0 - MASK_ALPHA, mask_overlay, MASK_ALPHA, 0)
        frame[mask_indices] = blended[mask_indices]

    # Contours et boîtes
    for item in visible_tracks:
        canonical_id, class_name, color, x1, y1, x2, y2, missed, track_mask = item

        if DRAW_CONTOURS and track_mask is not None:
            mask_uint8 = track_mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(frame, contours, -1, color, 2)

        box_color = color if missed == 0 else (0, 165, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

        status = "TRACKING" if missed == 0 else "PREDICTED"
        label = f"ID:{canonical_id} | {class_name} | {status}"

        # Fond pour meilleure lisibilité du texte
        (w_txt, h_txt), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y_text = max(20, y1 - 8)
        cv2.rectangle(frame, (x1, y_text - h_txt - 4), (x1 + w_txt + 4, y_text + 4), (0, 0, 0), -1)
        cv2.putText(frame, label, (x1 + 2, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1)

    return len(visible_tracks)


# ============================================================
# 6. TRAITEMENT VIDÉO PRINCIPAL
# ============================================================

def process_video(video_path, output_path=None):
    source = int(video_path) if str(video_path).isdigit() else video_path
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERREUR] Impossible d'ouvrir la vidéo : {video_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_input = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps_input) or fps_input <= 0:
        fps_input = 30.0

    out = None
    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(output_file), fourcc, fps_input, (width, height))
        if not out.isOpened():
            cap.release()
            raise RuntimeError("Impossible de créer la vidéo de sortie.")

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    use_amp = use_cuda and USE_AMP

    if use_cuda:
        torch.backends.cudnn.benchmark = True
        if USE_TF32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        print("[GPU]", torch.cuda.get_device_name(0))
    else:
        print("[INFO] GPU indisponible : exécution sur CPU.")

    print("[INFO] Chargement de Mask R-CNN ResNet-50 FPN...")
    model, coco_classes = create_model(device)
    print("[INFO] Modèle Mask R-CNN chargé.")

    # Tracker DeepSORT + Banque Re-ID
    tracker = create_tracker(use_cuda)
    reid_memory = LongTermReIDMemory(
        threshold=REID_SIMILARITY_THRESHOLD,
        max_archive_frames=MAX_ARCHIVE_FRAMES,
    )

    window_name = "Mask R-CNN + DeepSORT (Robuste Occlusions & Virages)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, DISPLAY_WIDTH, DISPLAY_HEIGHT)

    frame_count = 0
    start_time = time.perf_counter()
    fps_display = 0.0

    print("\n========================================================")
    print(" SUIVI MASK R-CNN + DEEPSORT ROBUSTE AUX OCCLUSIONS")
    print(" Dispositif :", device)
    print(" Précision  : FP16 (AMP)" if use_amp else " FP32")
    print(" Embedder   :", EMBEDDER)
    print(" Source     :", video_path)
    print("========================================================\n")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            frame_start = time.perf_counter()

            # ----------------------------------------------------
            # 1. Amortissement de vélocité Kalman (Velocity Damping)
            # ----------------------------------------------------
            # Évite que les boîtes d'objets en virage ou masqués
            # ne s'enfuient tout droit dans le décor
            for track in tracker.tracker.tracks:
                if track.time_since_update > 0:
                    track.mean[4:6] *= 0.5  # Amortissement cinématique progressif

            # ----------------------------------------------------
            # 2. Inférence Mask R-CNN
            # ----------------------------------------------------
            tensor = prepare_frame(frame, device)

            with torch.inference_mode():
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        prediction = model([tensor])[0]
                else:
                    prediction = model([tensor])[0]

            # ----------------------------------------------------
            # 3. Extraction des Détections et Masques
            # ----------------------------------------------------
            detections, detection_masks, xyxy_boxes = get_detections(
                prediction, coco_classes
            )

            iou_matrix = compute_mutual_ious(xyxy_boxes)

            # ----------------------------------------------------
            # 4. Mise à jour DeepSORT (Embedder MobileNet)
            # ----------------------------------------------------
            tracks = tracker.update_tracks(
                detections,
                frame=frame,
                others=detection_masks,
                instance_masks=None,  # Évite la corruption de fond gris lors d'occlusion partielle
            )

            # ----------------------------------------------------
            # 5. Dessin et Résolution Re-ID
            # ----------------------------------------------------
            active_tracks = draw_tracks(
                frame,
                tracks,
                reid_memory,
                frame_count,
                iou_matrix,
                xyxy_boxes,
            )

            # ----------------------------------------------------
            # 6. Mesure FPS
            # ----------------------------------------------------
            if use_cuda:
                torch.cuda.synchronize()

            elapsed = max(time.perf_counter() - frame_start, 1e-6)
            fps_current = 1.0 / elapsed
            fps_display = (
                fps_current
                if fps_display == 0
                else (1.0 - FPS_ALPHA) * fps_display + FPS_ALPHA * fps_current
            )

            if SHOW_FPS:
                cv2.rectangle(frame, (10, 10), (280, 115), (0, 0, 0), -1)
                cv2.putText(
                    frame,
                    f"FPS: {fps_display:.1f}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.putText(
                    frame,
                    f"Detections: {len(detections)}",
                    (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                )
                cv2.putText(
                    frame,
                    f"Active tracks: {active_tracks}",
                    (20, 95),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    1,
                )

            # ----------------------------------------------------
            # 7. Affichage et Écriture
            # ----------------------------------------------------
            cv2.imshow(window_name, frame)

            if out is not None:
                out.write(frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[INFO] Interruption par l'utilisateur.")
                break

    finally:
        cap.release()
        if out is not None:
            out.release()
        cv2.destroyAllWindows()
        if use_cuda:
            torch.cuda.empty_cache()

    total_time = time.perf_counter() - start_time
    average_fps = frame_count / max(total_time, 1e-6)

    print("\n========================================================")
    print(" FIN DU TRAITEMENT")
    print("========================================================")
    print(f"Trames traitées         : {frame_count}")
    print(f"Temps total             : {total_time:.2f} s")
    print(f"FPS moyen               : {average_fps:.2f}")
    print(f"Identités Re-ID uniques : {len(reid_memory.memory)}")
    if output_path:
        print(f"Vidéo enregistrée dans  : {output_path}")


# ============================================================
# 7. POINT D'ENTRÉE
# ============================================================

if __name__ == "__main__":
    video_input = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Séance 6/videos/vtest.avi"
    )

    video_output = (
        sys.argv[2]
        if len(sys.argv) > 2
        else "Séance 6/outputs/maskrcnn_output.mp4"
    )

    process_video(video_input, video_output)
