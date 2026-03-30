"""
Vision Node: Open-Vocabulary Detection ROS 2 Node (Grounded-SAM)
=================================================================
Dedicated ROS 2 node for object detection using GroundingDINO + SAM.
Accepts text prompts via /vision/prompt to detect arbitrary objects.
Publishes detections (boxes + masks) to /person_detection.

Part of the 3-node Person Learning System architecture:
  /vision_node -> /person_tracker -> /task_planner

Inputs:
  /camera/image_raw (sensor_msgs/Image) — camera feed (or built-in webcam)
  /vision/prompt   (std_msgs/String)    — comma-separated object labels

Outputs:
  /person_detection (std_msgs/String)   — JSON with persons + object detections
"""

import json
import time
from typing import Optional, Dict, List, Tuple

import cv2
import numpy as np
import yaml  # Added for objects.yaml loading

# Conditional import for ROS 2
try:
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import String
    ROS2_AVAILABLE = True
except ImportError:
    ROS2_AVAILABLE = False
    Node = object
    String = object

from ..core.grounded_sam import GroundedSAMProcessor


class VisionNode(Node):
    """
    ROS 2 Node for open-vocabulary object detection.

    Responsibilities:
    - Accept text prompts specifying what objects to detect
    - Detect persons (always on) + prompted objects from camera feed
    - Generate segmentation masks for detected objects via SAM
    - Publish structured detections to /person_detection topic

    This node does NOT do identity recognition — that's /person_tracker's job.
    """

    def __init__(self):
        if ROS2_AVAILABLE:
            super().__init__('vision_node')

            # Declare parameters
            self.declare_parameter('dino_model', 'IDEA-Research/grounding-dino-tiny')
            self.declare_parameter('sam_model', 'sam2_b.pt')
            self.declare_parameter('box_threshold', 0.35)
            self.declare_parameter('text_threshold', 0.25)
            self.declare_parameter('publish_rate', 15.0)
            self.declare_parameter('show_debug_window', True)
            self.declare_parameter('use_webcam', True)
            self.declare_parameter('camera_id', 0)
            self.declare_parameter('device', '')
            self.declare_parameter('load_config_labels', True)  # New parameter

            # Get parameters
            dino_model = self.get_parameter('dino_model').value
            sam_model = self.get_parameter('sam_model').value
            box_threshold = self.get_parameter('box_threshold').value
            text_threshold = self.get_parameter('text_threshold').value
            publish_rate = self.get_parameter('publish_rate').value
            self.show_debug = self.get_parameter('show_debug_window').value
            self.use_webcam = self.get_parameter('use_webcam').value
            self.camera_id = self.get_parameter('camera_id').value
            device = self.get_parameter('device').value or None
            load_config_labels = self.get_parameter('load_config_labels').value
        else:
            # Standalone mode defaults
            dino_model = 'IDEA-Research/grounding-dino-tiny'
            sam_model = 'sam2_b.pt'
            box_threshold = 0.35
            text_threshold = 0.25
            publish_rate = 15.0
            self.show_debug = True
            self.use_webcam = True
            self.camera_id = 0
            device = None
            load_config_labels = True  # Default to true for standalone validation

        # ── Current prompt state ──
        # The active text prompt for object detection.
        self._current_prompt: str = ''

        # Load labels from objects.yaml if requested
        if load_config_labels:
            import os
            # Attempt to find objects.yaml (works in standalone and ROS)
            possible_paths = [
                'config/objects.yaml',
                'src/person_perception/config/objects.yaml',
                '../config/objects.yaml'
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    try:
                        with open(path, 'r') as f:
                            cfg = yaml.safe_load(f)
                            if 'labels' in cfg:
                                self._current_prompt = ', '.join(cfg['labels'])
                                self._log(f'Loaded {len(cfg["labels"])} labels from {path}')
                                break
                    except Exception as e:
                        self._log(f'Failed to load {path}: {e}', level='warn')

        # ── Initialize Grounded-SAM processor ──
        self._log('Initializing GroundedSAMProcessor (NimbRo Edition)...')
        self.processor = GroundedSAMProcessor(
            dino_model=dino_model,
            sam_model=sam_model,
            device=device,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
        )

        # ── Camera setup ──
        self.cap: Optional[cv2.VideoCapture] = None
        if self.use_webcam:
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                self._log('ERROR: Failed to open webcam', level='error')
                raise RuntimeError(f'Failed to open webcam {self.camera_id}')
            self._log(f'Webcam {self.camera_id} opened successfully')

        # ── ROS 2 pub/sub ──
        self.publisher = None
        self.prompt_sub = None

        if ROS2_AVAILABLE:
            # Publisher: detection results
            self.publisher = self.create_publisher(
                String,
                '/person_detection',
                10,
            )

            # Subscriber: text prompt for open-vocabulary detection
            self.prompt_sub = self.create_subscription(
                String,
                '/vision/prompt',
                self._prompt_callback,
                10,
            )

            # Timer: main processing loop
            self.timer = self.create_timer(
                1.0 / publish_rate, self.process_callback
            )

        # ── Debug window ──
        if self.show_debug:
            self.window_name = 'Vision Node — Grounded-SAM'
            try:
                cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(self.window_name, 960, 720)
            except Exception as e:
                self._log(f'OpenCV window init failed: {e}', level='warn')
                self._log('Tip: If you are seeing this on Windows, try: pip install opencv-python --force-reinstall', level='info')
                self.show_debug = False

        self._log('Vision Node (Grounded-SAM) started!')

    # ─────────────────────────────────────────
    # Logging
    # ─────────────────────────────────────────
    def _log(self, msg: str, level: str = 'info'):
        """Log message via ROS 2 or print."""
        if ROS2_AVAILABLE and hasattr(self, 'get_logger'):
            logger = self.get_logger()
            if level == 'error':
                logger.error(msg)
            elif level == 'warn':
                logger.warn(msg)
            else:
                logger.info(msg)
        else:
            print(f'[VisionNode] [{level.upper()}] {msg}')

    # ─────────────────────────────────────────
    # Prompt handling
    # ─────────────────────────────────────────
    def _prompt_callback(self, msg):
        """
        ROS 2 callback for /vision/prompt.

        Accepts comma-separated object labels:
          "chocolate egg, tea bag, bottle"
          "person"  (redundant but harmless)
          ""        (clears prompt, only person detection)
        """
        new_prompt = msg.data.strip()
        if new_prompt != self._current_prompt:
            self._current_prompt = new_prompt
            if new_prompt:
                self._log(f'Prompt updated: "{new_prompt}"')
            else:
                self._log('Prompt cleared — person detection only')

    def set_prompt(self, prompt: str):
        """Set the detection prompt programmatically (standalone mode)."""
        self._current_prompt = prompt.strip()
        self._log(f'Prompt set: "{self._current_prompt}"')

    # ─────────────────────────────────────────
    # Frame acquisition
    # ─────────────────────────────────────────
    def _get_frame(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Get a frame from camera. Returns (color_image, depth_image)."""
        if self.use_webcam and self.cap is not None:
            ret, frame = self.cap.read()
            if not ret:
                return None, None
            return frame, None
        else:
            # RealSense path — would need pyrealsense2 pipeline
            # For demo purposes, we only support webcam in this workspace
            return None, None

    # ─────────────────────────────────────────
    # Shirt color detection (lightweight, no model needed)
    # ─────────────────────────────────────────
    def _detect_shirt_color(
        self,
        image: np.ndarray,
        bbox: List[int],
    ) -> Optional[str]:
        """Classify shirt color using HSV analysis on the torso region."""
        x1, y1, x2, y2 = bbox
        h = y2 - y1
        w = x2 - x1

        # Extract torso region (middle 40% of person height)
        torso_y1 = y1 + int(h * 0.25)
        torso_y2 = y1 + int(h * 0.65)
        torso_x1 = x1 + int(w * 0.2)
        torso_x2 = x2 - int(w * 0.2)

        if torso_y2 <= torso_y1 or torso_x2 <= torso_x1:
            return None

        torso = image[torso_y1:torso_y2, torso_x1:torso_x2]
        if torso.size == 0:
            return None

        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)

        mean_s = np.mean(s_ch)
        mean_v = np.mean(v_ch)
        mean_h = np.mean(h_ch)

        if mean_s < 40:
            if mean_v < 80:
                return 'Black'
            elif mean_v > 180:
                return 'White'
            else:
                return 'Grey'

        if mean_h < 10 or mean_h > 170:
            return 'Red'
        elif 10 <= mean_h < 25:
            return 'Orange'
        elif 25 <= mean_h < 35:
            return 'Yellow'
        elif 35 <= mean_h < 85:
            return 'Green'
        elif 85 <= mean_h < 130:
            return 'Blue'
        elif 130 <= mean_h < 170:
            return 'Purple'

        return None

    # ─────────────────────────────────────────
    # Main processing callback
    # ─────────────────────────────────────────
    def process_callback(self):
        """Main processing callback — runs at configured rate."""
        color_image, depth_image = self._get_frame()
        if color_image is None:
            return None

        # ── Detect persons + prompted objects ──
        persons_raw, object_dets = self.processor.detect_persons_and_objects(
            color_image, self._current_prompt
        )

        # ── Build person entries with attributes ──
        persons = []
        for p in persons_raw:
            bbox = p['bbox']
            attrs = []

            # Shirt color
            shirt = self._detect_shirt_color(color_image, bbox)
            if shirt:
                attrs.append(f'{shirt}_Shirt')

            persons.append({
                'bbox': bbox,
                'confidence': p['score'],
                'distance_m': None,
                'attributes': attrs,
            })

        # Sort by area (largest first = closest)
        persons.sort(
            key=lambda p: (p['bbox'][2] - p['bbox'][0])
                          * (p['bbox'][3] - p['bbox'][1]),
            reverse=True,
        )

        # ── Build object detection entries (JSON-safe) ──
        detections_json = []
        for d in object_dets:
            entry = {
                'label': d['label'],
                'score': d['score'],
                'bbox': d['bbox'],
            }
            if 'mask_rle' in d:
                entry['mask_rle'] = d['mask_rle']
            detections_json.append(entry)

        # ── Build message ──
        msg_data = {
            'timestamp': int(time.time() * 1000),
            'prompt': self._current_prompt,
            'detections': detections_json,
            'persons': persons,
        }

        # ── Publish (ROS 2) ──
        if self.publisher is not None:
            msg = String()
            msg.data = json.dumps(msg_data)
            self.publisher.publish(msg)

        # ── Debug visualization ──
        if self.show_debug:
            self._visualize(color_image, persons, object_dets)

        return msg_data

    # ─────────────────────────────────────────
    # Visualization
    # ─────────────────────────────────────────
    def _visualize(
        self,
        image: np.ndarray,
        persons: List[Dict],
        object_dets: List[Dict],
    ):
        """Draw detection boxes, masks, and labels on the debug window."""
        annotated = image.copy()

        # Draw object detections with masks
        if object_dets:
            annotated = self.processor.draw_detections(annotated, object_dets)

        # Draw persons
        for i, person in enumerate(persons):
            x1, y1, x2, y2 = person['bbox']
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label = f"Person {i} ({person['confidence']:.2f})"
            cv2.putText(
                annotated, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
            )

            # Attributes
            attrs = person.get('attributes', [])
            if attrs:
                attr_text = ', '.join(attrs)
                cv2.putText(
                    annotated, attr_text, (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1,
                )

        # Draw header
        info = f"Persons: {len(persons)} | Objects: {len(object_dets)}"
        if self._current_prompt:
            info += f" | Prompt: \"{self._current_prompt}\""
        cv2.putText(
            annotated, info, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
        )

        try:
            cv2.imshow(self.window_name, annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                self._log('ESC pressed. Shutting down...')
                self.shutdown()
        except Exception as e:
            if self.show_debug:
                self._log(f'Debug window draw failed: {e}', level='warn')
                self.show_debug = False  # Disable to avoid repeated logs

    # ─────────────────────────────────────────
    # Shutdown
    # ─────────────────────────────────────────
    def shutdown(self):
        """Clean shutdown."""
        if self.cap is not None:
            self.cap.release()

        self.processor.release()

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

        if ROS2_AVAILABLE:
            try:
                self.timer.cancel()
            except Exception:
                pass
            rclpy.shutdown()


def main(args=None):
    """Entry point for the vision node."""
    if not ROS2_AVAILABLE:
        print('=' * 60)
        print('WARNING: ROS 2 not detected — running in standalone mode')
        print('Type a prompt and press Enter to detect objects.')
        print('Press ESC in the window to quit.')
        print('=' * 60)

        node = VisionNode()

        # Allow setting prompt interactively in standalone mode
        import threading

        def prompt_input_loop():
            while True:
                try:
                    prompt = input('\n[PROMPT] Enter objects to detect '
                                   '(comma-separated, empty=persons only): ')
                    node.set_prompt(prompt)
                except (EOFError, KeyboardInterrupt):
                    break

        input_thread = threading.Thread(
            target=prompt_input_loop, daemon=True
        )
        input_thread.start()

        try:
            while True:
                result = node.process_callback()
                if result is None:
                    break
        except KeyboardInterrupt:
            print('\nShutting down Vision Node...')
        finally:
            node.shutdown()
        return

    rclpy.init(args=args)
    node = VisionNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Keyboard interrupt received')
    finally:
        node.shutdown()
        node.destroy_node()


if __name__ == '__main__':
    main()
