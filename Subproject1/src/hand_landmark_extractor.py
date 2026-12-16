"""
Hand landmark extractor.

MediaPipe looks at an image and, when it finds a hand, returns 21 keypoints
(wrist, finger joints, and fingertips). This class wraps that detector so the
rest of the assignment can ask for those points without dealing with MediaPipe
directly.

Typical use on one photograph (OpenCV reads images in BGR order):

    extractor = HandLandmarkExtractor()
    hands = extractor.process_image_landmarks(image)
    table = extractor.hands_data_to_dataframe(hands)
    extractor.close()

`hands` is a list with one dictionary per detected hand. `table` is one row
per hand: a label (Left/Right) plus 21 x 3 coordinates (63 numbers).
"""

import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import logging
import warnings
import pandas as pd
from typing import Dict as _DictAlias  # readability alias only

# MediaPipe does not ship the hand detector inside the Python package.
# The weights are a separate file, downloaded once into models/.
_HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# One detected hand, as a dictionary. A list of those is the usual return value.
HandData = _DictAlias[str, Any]
HandsDataList = List[HandData]
# (21, 3) in normalised units, or (21, 2) in pixels.
LandmarksArray = np.ndarray

# Pairs of landmark indices that form the skeleton drawn on the image.
# The numbers are the positions in landmark_names (0 = wrist, 4 = thumb tip, ...).
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
    (0, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (0, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (0, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (5, 9), (9, 13), (13, 17)  # Palm
]


def _hand_model_path() -> str:
    """Return the path of the hand-detector weights, downloading them if needed.

    The file is stored next to this module, in a folder named models/, so the
    download happens only the first time the extractor is created.
    A file smaller than 1000 bytes is treated as a failed download and fetched again.
    """
    directory = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "hand_landmarker.task")
    if not os.path.isfile(path) or os.path.getsize(path) < 1000:
        urllib.request.urlretrieve(_HAND_MODEL_URL, path)
    return path


class HandLandmarkExtractor:
    """Find hands in an image and return their 21 keypoints.

    Call process_image_landmarks for the coordinates used as features.
    Call hands_data_to_dataframe to turn those coordinates into one table row
    per hand. 
    Call draw_landmarks only when you want to see the points.
    Call close when you are finished, so the detector releases its memory.
    """
    
    def __init__(self, 
                 static_image_mode: bool = True,
                 max_num_hands: int = 2,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5,
                 suppress_warnings: bool = True):
        """Create the detector.

        static_image_mode: True for photographs (each image is independent).
            False for a camera, where MediaPipe tracks the hand from frame to frame.
        max_num_hands: how many hands to look for. A letter is usually one hand.
        min_detection_confidence: ignore a hand found with confidence below this.
        min_tracking_confidence: used only in camera mode, to keep a track.
        suppress_warnings: MediaPipe prints noisy warnings; hide them by default.
        """
        # MediaPipe logs a lot of internal messages that are not useful here.
        if suppress_warnings:
            logging.getLogger('mediapipe').setLevel(logging.ERROR)
            warnings.filterwarnings('ignore', category=UserWarning)

        self._static_image_mode = static_image_mode
        # Camera mode needs a timestamp that increases on every frame.
        self._video_timestamp_ms = 0

        # Pieces of MediaPipe's hand detector, imported here so the rest of the
        # file only needs "import mediapipe as mp":
        # - base_options: where the model file is, and whether to run on CPU or GPU
        # - HandLandmarker: the detector itself
        # - HandLandmarkerOptions: detection thresholds and how many hands to find
        # - vision_task_running_mode: one photograph (IMAGE) or a camera stream (VIDEO)
        from mediapipe.tasks.python.core import base_options as base_options_lib
        from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
        from mediapipe.tasks.python.vision.core import vision_task_running_mode

        # IMAGE mode looks at one picture. VIDEO mode expects a stream.
        running_mode = (
            vision_task_running_mode.VisionTaskRunningMode.IMAGE
            if static_image_mode
            else vision_task_running_mode.VisionTaskRunningMode.VIDEO
        )
        ########################### original #####################################
        # On macOS the CPU path crashes inside MediaPipe's graphics helper.
        # The GPU path works, but it requires an RGBA image rather than RGB.
        # self._use_rgba = sys.platform == "darwin"

        ########################### modified #####################################
        # Use CPU + RGB because the GPU delegate returned zero detections
        # on the Intel macOS environment during validation.
        self._use_rgba = False

        delegate = (
            base_options_lib.BaseOptions.Delegate.GPU
            if self._use_rgba
            else base_options_lib.BaseOptions.Delegate.CPU
        )
        options = HandLandmarkerOptions(
            base_options=base_options_lib.BaseOptions(
                model_asset_path=_hand_model_path(),
                delegate=delegate,
            ),
            running_mode=running_mode,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.hands = HandLandmarker.create_from_options(options)

        # MediaPipe always returns the 21 points in this order.
        # Index 0 is the wrist. Each finger then runs from the palm out to the tip.
        # CMC/MCP/PIP/DIP/IP are the joint names along that finger.
        self.landmark_names = [
            'WRIST', 'THUMB_CMC', 'THUMB_MCP', 'THUMB_IP', 'THUMB_TIP',
            'INDEX_FINGER_MCP', 'INDEX_FINGER_PIP', 'INDEX_FINGER_DIP', 'INDEX_FINGER_TIP',
            'MIDDLE_FINGER_MCP', 'MIDDLE_FINGER_PIP', 'MIDDLE_FINGER_DIP', 'MIDDLE_FINGER_TIP',
            'RING_FINGER_MCP', 'RING_FINGER_PIP', 'RING_FINGER_DIP', 'RING_FINGER_TIP',
            'PINKY_MCP', 'PINKY_PIP', 'PINKY_DIP', 'PINKY_TIP'
        ]

    def process_image_landmarks(self, image: np.ndarray) -> List[HandData]:
        """Find every hand and return its keypoints in normalised coordinates.

        Pass `image` in BGR order, as `cv2.imread` and a camera frame already are.
        This method converts that array to RGB, which is what MediaPipe requires.

        Each item in the returned list is a dictionary:
        - handedness: 'Left', 'Right', or 'Unknown'
        - landmarks: 21 dictionaries with name, x, y, z
        - landmarks_normalized: array of shape (21, 3)

        x and y are fractions of the image width and height, so 0 is the
        top-left and 1 is the bottom-right. z is MediaPipe's relative depth,
        not a pixel. An empty list means no hand was found.
        """
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a np.ndarray (BGR)")
        if image.ndim not in (2, 3):
            raise ValueError("image must have 2 or 3 dimensions (HxW or HxWxC)")
        # MediaPipe expects RGB. OpenCV stores BGR, so convert first.
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        hands, labels = self._detect(rgb_image)

        output: List[Dict[str, Any]] = []
        for idx, hand_landmarks in enumerate(hands):
            output.append({
                'handedness': labels[idx] if idx < len(labels) else 'Unknown',
                'landmarks': self._extract_landmarks(hand_landmarks),
                'landmarks_normalized': self._extract_landmarks_normalized(hand_landmarks)
            })
        return output

    def process_image_landmarks_pixel(self, image: np.ndarray) -> List[HandData]:
        """Same search as process_image_landmarks, but x and y are pixels.

        Useful for drawing. For a feature table, prefer the normalised
        coordinates: they do not change when the photograph is a different size.
        """
        if not isinstance(image, np.ndarray):
            raise TypeError("image must be a np.ndarray (BGR)")
        if image.ndim not in (2, 3):
            raise ValueError("image must have 2 or 3 dimensions (HxW or HxWxC)")
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        hands, labels = self._detect(rgb_image)

        output: List[Dict[str, Any]] = []
        for idx, hand_landmarks in enumerate(hands):
            output.append({
                'handedness': labels[idx] if idx < len(labels) else 'Unknown',
                'landmarks_pixel': self._extract_landmarks_pixel(hand_landmarks, image.shape)
            })
        return output

    def hands_data_to_dataframe(self, hands_data: HandsDataList) -> 'pd.DataFrame':
        """Turn the list of hands into a table with one row per hand.

        Columns are 'hand' and then WRIST_x, WRIST_y, WRIST_z, THUMB_CMC_x, ...
        That is 1 + 21 x 3 = 64 columns. The 63 coordinates are the features
        for the classifier; 'hand' says which hand was seen.

        Coordinates are the normalised ones (about 0 to 1), so two photographs
        of the same letter can be compared even if one image is larger.
        """

        rows: List[Dict[str, Any]] = []

        for hand_data in hands_data:
            handedness = hand_data.get('handedness', 'Unknown')
            ln = hand_data.get('landmarks_normalized', None)
            landmarks = hand_data.get('landmarks', [])

            flat: Dict[str, Any] = { 'hand': handedness }

            # Prefer normalized ndarray if available; otherwise fall back to dict list
            if isinstance(ln, np.ndarray) and ln.ndim == 2 and ln.shape[0] >= 1 and ln.shape[1] >= 3:
                count = min(len(self.landmark_names), ln.shape[0])
                for idx in range(count):
                    name = self.landmark_names[idx]
                    flat[f'{name}_x'] = float(ln[idx, 0])
                    flat[f'{name}_y'] = float(ln[idx, 1])
                    flat[f'{name}_z'] = float(ln[idx, 2])
            else:
                # Fallback: use per-landmark dicts with names/x/y/z if present
                count = min(len(self.landmark_names), len(landmarks))
                for idx in range(count):
                    name = self.landmark_names[idx]
                    lm = landmarks[idx]
                    flat[f'{name}_x'] = float(lm.get('x', 0.0))
                    flat[f'{name}_y'] = float(lm.get('y', 0.0))
                    flat[f'{name}_z'] = float(lm.get('z', 0.0))

            rows.append(flat)

        return pd.DataFrame(rows)

    def process_image_to_dataframe(self, image: np.ndarray) -> 'pd.DataFrame':
        """Detect hands in `image` and return them as a table. See hands_data_to_dataframe."""
        hands = self.process_image_landmarks(image)
        return self.hands_data_to_dataframe(hands)

    def _extract_landmarks(self, hand_landmarks) -> List[Dict[str, float]]:
        """Copy one hand's 21 points into dictionaries named WRIST, THUMB_TIP, and so on."""
        landmarks = []
        for idx, landmark in enumerate(hand_landmarks):
            landmark_data = {
                'name': self.landmark_names[idx],
                'x': landmark.x,
                'y': landmark.y,
                'z': landmark.z,
                'visibility': getattr(landmark, 'visibility', 1.0)
            }
            landmarks.append(landmark_data)
        return landmarks
    
    def _extract_landmarks_normalized(self, hand_landmarks) -> LandmarksArray:
        """Same 21 points as an array of shape (21, 3): columns are x, y, z."""
        landmarks = []
        for landmark in hand_landmarks:
            landmarks.append([landmark.x, landmark.y, landmark.z])
        return np.array(landmarks)
    
    def _extract_landmarks_pixel(self, hand_landmarks, image_shape: Tuple[int, int, int]) -> LandmarksArray:
        """Same points in pixels. x is a column, y is a row, both counted from the top-left."""
        height, width = image_shape[:2]
        landmarks = []
        for landmark in hand_landmarks:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            landmarks.append([x, y])
        return np.array(landmarks)
    
    def _detect(self, rgb_image: np.ndarray):
        """Run the detector.

        Returns two lists of the same length: the landmark points of each hand,
        and a 'Left' or 'Right' label for that hand. Both lists are empty when
        no hand is found.

        In camera mode MediaPipe rejects a timestamp that does not move forward,
        so each call uses a clock value strictly larger than the previous one.
        """
        if self._use_rgba:
            frame = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2RGBA)
            image_format = mp.ImageFormat.SRGBA
        else:
            frame = rgb_image
            image_format = mp.ImageFormat.SRGB
        mp_image = mp.Image(
            image_format=image_format,
            data=np.ascontiguousarray(frame),
        )
        if self._static_image_mode:
            result = self.hands.detect(mp_image)
        else:
            now_ms = int(time.monotonic() * 1000)
            if now_ms <= self._video_timestamp_ms:
                now_ms = self._video_timestamp_ms + 1
            self._video_timestamp_ms = now_ms
            result = self.hands.detect_for_video(mp_image, now_ms)

        if not result.hand_landmarks:
            return [], []

        labels = []
        for cats in result.handedness:
            label = "Unknown"
            if cats:
                label = cats[0].category_name or cats[0].display_name or "Unknown"
            labels.append(label)
        return result.hand_landmarks, labels

    def draw_landmarks(self, image: np.ndarray, 
                      landmarks_data: List[HandData]) -> np.ndarray:
        """Return a copy of `image` with a green dot on each keypoint and a blue skeleton.

        `landmarks_data` is the list returned by process_image_landmarks.
        The original image is not changed.
        """
        output_image = image.copy()
        height, width = image.shape[:2]
        
        for hand_data in landmarks_data:
            landmarks = hand_data['landmarks']
            
            # Draw landmarks as circles
            for landmark in landmarks:
                x = int(landmark['x'] * width)
                y = int(landmark['y'] * height)
                cv2.circle(output_image, (x, y), 3, (0, 255, 0), -1)
            
            # Draw connections between landmarks
            for start_idx, end_idx in HAND_CONNECTIONS:
                if start_idx < len(landmarks) and end_idx < len(landmarks):
                    start_x = int(landmarks[start_idx]['x'] * width)
                    start_y = int(landmarks[start_idx]['y'] * height)
                    end_x = int(landmarks[end_idx]['x'] * width)
                    end_y = int(landmarks[end_idx]['y'] * height)
                    cv2.line(output_image, (start_x, start_y), (end_x, end_y), (255, 0, 0), 2)
        
        return output_image
    
    def close(self) -> None:
        """Release the detector. Call this when the camera loop or the notebook finishes."""
        if hasattr(self, 'hands') and self.hands is not None:
            try:
                self.hands.close()
            except Exception:
                # Ignore errors while shutting down
                pass

    def __del__(self):
        """If close() was forgotten, try it when the object is discarded."""
        try:
            self.close()
        except Exception:
            pass
