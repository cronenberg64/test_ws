"""
Open-Vocabulary Detection Module: GroundingDINO + SAM 2
======================================================
Exactly matches the NimbRo Team (RoboCup 2024) methodology.
Uses GroundingDINO for high-precision text-to-box grounding
and SAM 2 for instance segmentation.

Optimized for RTX 4070 (8GB VRAM):
  - IDEA-Research GroundingDINO Tiny (via Transformers)
  - SAM 2 Base (sam2_b.pt) for high-precision masks
  - Single-Pass Optimization: Combined person + object detection
"""

import time
import gc
from typing import List, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

# Conditional torch import
try:
    import torch
    from contextlib import nullcontext as _nullcontext
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    _nullcontext = None

# Transformers for GroundingDINO
try:
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

# Ultralytics for SAM 2
try:
    from ultralytics import SAM
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False


def rle_encode(mask: np.ndarray) -> Dict:
    """Run-length encode a binary mask for compact JSON serialization."""
    from itertools import groupby
    flat = mask.flatten(order='C')
    if flat.max() > 1:
        flat = (flat > 127).astype(np.uint8)
    runs = []
    for val, group in groupby(flat):
        runs.append((int(val), sum(1 for _ in group)))
    counts = []
    if not runs:
        return {'counts': [], 'size': [int(mask.shape[0]), int(mask.shape[1])]}
    if runs[0][0] == 1:
        counts.append(0)
    for val, length in runs:
        counts.append(length)
    return {'counts': counts, 'size': [int(mask.shape[0]), int(mask.shape[1])]}


class GroundedSAMProcessor:
    """
    Open-vocabulary object detection + instance segmentation (NimbRo Edition).
    
    Uses GroundingDINO (Transformers) + SAM 2 (Ultralytics).
    """

    def __init__(
        self,
        dino_model: str = "IDEA-Research/grounding-dino-tiny",
        sam_model: str = "sam2_b.pt",
        device: Optional[str] = None,
        box_threshold: float = 0.35,
        text_threshold: float = 0.25,
    ):
        """
        Initialize the GroundingDINO + SAM 2 pipeline.

        Args:
            dino_model: HuggingFace model ID for GroundingDINO.
            sam_model: SAM 2 weight file (e.g., 'sam2_b.pt').
            device: 'cuda' or 'cpu'.
            box_threshold: DINO confidence for object boxes.
            text_threshold: DINO threshold for text-to-object association.
        """
        if not TRANSFORMERS_AVAILABLE or not ULTRALYTICS_AVAILABLE:
            raise ImportError("Missing dependencies: pip install transformers timm ultralytics")

        # Auto-detect device
        if device is None:
            self.device = "cuda" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"
        else:
            self.device = device

        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self._dino_id = dino_model
        self._sam_file = sam_model

        # Lazy-loaded models
        self._processor: Optional[AutoProcessor] = None
        self._detector: Optional[AutoModelForZeroShotObjectDetection] = None
        self._sam: Optional[SAM] = None

        if self.device == 'cuda':
            self._log(f'CUDA detected! Using GPU: {torch.cuda.get_device_name(0)}')
        else:
            self._log('Running on CPU (No CUDA detected).', level='warn')

        self._log(f'Initialized GroundedSAM (NimbRo Edition) with {dino_model} + {sam_model}')

    def _log(self, msg: str, level: str = 'info'):
        print(f'[GroundedSAM] [{level.upper()}] {msg}')

    def _ensure_models_loaded(self):
        """Lazy-load GroundingDINO and SAM 2."""
        if self._detector is None:
            self._log(f"Loading GroundingDINO: {self._dino_id}...")
            self._processor = AutoProcessor.from_pretrained(self._dino_id)
            self._detector = AutoModelForZeroShotObjectDetection.from_pretrained(self._dino_id).to(self.device)
            self._log("GroundingDINO loaded.")

        if self._sam is None:
            self._log(f"Loading SAM 2: {self._sam_file}...")
            self._sam = SAM(self._sam_file)
            self._log("SAM 2 loaded.")

    def detect(self, image: np.ndarray, text_prompt: str) -> List[Dict]:
        """
        Detect objects using GroundingDINO (Transformers).
        
        Note: Prompts are joined by ' . ' for better DINO grounding.
        """
        self._ensure_models_loaded()
        
        # Format prompt for GroundingDINO (e.g. "person . cup . bottle .")
        clean_prompt = text_prompt.replace(",", " . ").strip()
        if not clean_prompt.endswith("."):
            clean_prompt += " ."

        # Convert image to PIL for the transformer processor
        pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        inputs = self._processor(images=pil_img, text=clean_prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad() if TORCH_AVAILABLE else _nullcontext():
            outputs = self._detector(**inputs)
            
            results = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[pil_img.size[::-1]] # Height, Width
            )

        detections = []
        if results and len(results) > 0:
            res = results[0]
            for score, label, box in zip(res["scores"], res["labels"], res["boxes"]):
                x1, y1, x2, y2 = map(int, box.tolist())
                detections.append({
                    "label": label,
                    "score": round(float(score), 4),
                    "bbox": [x1, y1, x2, y2]
                })

        if self.device == 'cuda':
            torch.cuda.empty_cache()
            
        return detections

    def segment(self, image: np.ndarray, bboxes: List[List[int]]) -> List[np.ndarray]:
        """Generate high-precision SAM 2 masks."""
        self._ensure_models_loaded()
        if not bboxes:
            return []

        with torch.no_grad() if TORCH_AVAILABLE else _nullcontext():
            results = self._sam.predict(
                source=image,
                bboxes=bboxes,
                verbose=False,
                device=self.device,
            )

        masks = []
        if results and len(results) > 0:
            result = results[0]
            if result.masks is not None:
                for mask_tensor in result.masks.data:
                    masks.append(mask_tensor.cpu().numpy().astype(np.uint8))
        return masks

    def detect_and_segment(self, image: np.ndarray, text_prompt: str) -> List[Dict]:
        """Full NimbRo pipeline: DINO -> SAM 2."""
        t0 = time.perf_counter()
        detections = self.detect(image, text_prompt)
        
        if not detections:
            return []

        bboxes = [d['bbox'] for d in detections]
        masks = self.segment(image, bboxes)

        for i, det in enumerate(detections):
            if i < len(masks):
                det['mask'] = masks[i]
                det['mask_rle'] = rle_encode(masks[i])
            else:
                h, w = image.shape[:2]
                det['mask'] = np.zeros((h, w), dtype=np.uint8)
                det['mask_rle'] = rle_encode(det['mask'])

        dt = time.perf_counter() - t0
        self._log(f'Detected {len(detections)} objects in {dt:.3f}s')
        return detections

    def detect_persons_and_objects(self, image: np.ndarray, object_prompt: str) -> Tuple[List[Dict], List[Dict]]:
        """Optimized single-pass pass for person + objects."""
        # Combine labels
        labels = [l.strip() for l in object_prompt.split(",") if l.strip()]
        if "person" not in [l.lower() for l in labels]:
            labels.insert(0, "person")
        
        full_prompt = " . ".join(labels)
        all_dets = self.detect(image, full_prompt)

        persons = []
        objects = []
        
        # Split logic: GroundingDINO labels can be subsets
        for det in all_dets:
            if det['label'].lower() == 'person':
                persons.append(det)
            else:
                objects.append(det)

        # Segment objects only
        obj_with_masks = []
        if objects:
            bboxes = [d['bbox'] for d in objects]
            masks = self.segment(image, bboxes)
            for i, det in enumerate(objects):
                if i < len(masks):
                    det['mask'] = masks[i]
                    det['mask_rle'] = rle_encode(masks[i])
                    obj_with_masks.append(det)

        return persons, obj_with_masks

    def draw_detections(self, image: np.ndarray, detections: List[Dict], alpha: float = 0.45) -> np.ndarray:
        """Visualize DINO boxes and SAM masks."""
        annotated = image.copy()
        colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255), (255, 0, 255)]
        
        for i, det in enumerate(detections):
            color = colors[i % len(colors)]
            x1, y1, x2, y2 = det['bbox']
            
            if 'mask' in det and det['mask'] is not None:
                mask = det['mask']
                if mask.shape[:2] != image.shape[:2]:
                    mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
                mask_overlay = annotated.copy()
                mask_overlay[mask > 0] = color
                annotated = cv2.addWeighted(annotated, 1 - alpha, mask_overlay, alpha, 0)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label = f"{det['label']} ({det['score']:.2f})"
            cv2.putText(annotated, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        return annotated

    def release(self):
        """Free GPU resources."""
        self._detector = None
        self._processor = None
        self._sam = None
        gc.collect()
        if TORCH_AVAILABLE and torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._log('Models released, GPU memory freed.')
