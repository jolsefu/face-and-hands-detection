import cv2
import mediapipe as mp
import numpy as np
import os

# Window settings - approximately half monitor size (1920x1080 / 2)
WINDOW_WIDTH = 960
WINDOW_HEIGHT = 720

# ==============================
# =  MEDIAPIPE INITIALIZATION  =
# ==============================

# Initialize MediaPipe Face Mesh
# Create a face detection model that tracks 468 facial landmarks
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    max_num_faces=1                # Track only one face
)

# Initialize MediaPipe Hands
# This creates a hand detection model that tracks 21 hand landmarks
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    max_num_hands=2                 # Track both hands
)

import numpy as np

def is_tongue_out(face_landmarks):
    """
    Detects if a face has its tongue out

    Args:
        face_landmarks: Facial landmarks (e.g., from MediaPipe)

    Returns:
        bool: True if tongue is sticking out, False otherwise.
    """

    # Upper and lower lips
    upper_lip = face_landmarks.landmark[13]
    lower_lip = face_landmarks.landmark[14]

    # Inner mouth landmarks (more precise)
    upper_inner = face_landmarks.landmark[12]
    lower_inner = face_landmarks.landmark[15]

    # Calculate both distances
    outer_opening = abs(upper_lip.y - lower_lip.y)
    inner_opening = abs(upper_inner.y - lower_inner.y)

    # Require both to exceed threshold
    return outer_opening > 0.05 and inner_opening > 0.030

def is_smiling(face_landmarks, width_height_threshold=2.0, curvature_threshold=0.02, tongue_threshold=0.05):
    """
    Detects if a face is smiling, ensuring no tongue is sticking out.

    Args:
        face_landmarks: Facial landmarks (e.g., from MediaPipe).
        width_height_threshold (float): Threshold for mouth width-to-height ratio.
        curvature_threshold (float): Threshold for mouth corner upward curvature.
        tongue_threshold (float): Threshold for tongue protrusion to rule out tongue sticking out.

    Returns:
        bool: True if smiling and no tongue is detected, False otherwise.
    """

    # Mouth corners
    left_corner = face_landmarks.landmark[61]   # Left mouth corner
    right_corner = face_landmarks.landmark[291] # Right mouth corner
    # Upper and lower lip midpoints
    upper_lip = face_landmarks.landmark[13]     # Upper lip center
    lower_lip = face_landmarks.landmark[14]     # Lower lip center
    # Points above mouth corners for curvature
    left_upper = face_landmarks.landmark[91]    # Above left mouth corner
    right_upper = face_landmarks.landmark[321]  # Above right mouth corner
    # Tongue tip (inner mouth landmark)
    tongue_tip = face_landmarks.landmark[17]    # Tongue tip or inner mouth center

    # Calculate mouth width and height
    mouth_width = np.linalg.norm(
        np.array([left_corner.x, left_corner.y]) - np.array([right_corner.x, right_corner.y])
    )
    mouth_height = np.linalg.norm(
        np.array([upper_lip.x, upper_lip.y]) - np.array([lower_lip.x, lower_lip.y])
    )

    # Normalize mouth width by face size (using eye corners as reference)
    left_eye_outer = face_landmarks.landmark[33]
    right_eye_outer = face_landmarks.landmark[263]
    face_width = np.linalg.norm(
        np.array([left_eye_outer.x, left_eye_outer.y]) - np.array([right_eye_outer.x, right_eye_outer.y])
    )
    normalized_mouth_width = mouth_width / face_width if face_width > 0 else mouth_width

    # Calculate width-to-height ratio
    mouth_ratio = normalized_mouth_width / mouth_height if mouth_height > 0 else 0

    # Check mouth corner curvature
    left_curvature = left_upper.y - left_corner.y  # Positive if mouth corner is below
    right_curvature = right_upper.y - right_corner.y
    avg_curvature = (left_curvature + right_curvature) / 2

    # Check for tongue protrusion (tongue tip below lower lip indicates tongue sticking out)
    tongue_protrusion = lower_lip.y - tongue_tip.y  # Positive if tongue is below lower lip

    # Smile detection: Requires wide mouth, upward curvature, and no significant tongue protrusion
    is_ratio_smiling = mouth_ratio > width_height_threshold
    is_curved_smiling = avg_curvature > curvature_threshold
    no_tongue = tongue_protrusion < tongue_threshold  # Tongue not sticking out significantly

    return is_ratio_smiling and is_curved_smiling and no_tongue

def is_peace_sign(hand_landmarks):
    """
    Detect peace sign by checking if index and middle fingers are extended
    while other fingers are folded.

    Args:
        hand_landmarks:
        - 4: Thumb tip
        - 8: Index finger tip
        - 12: Middle finger tip
        - 16: Ring finger tip
        - 20: Pinky tip
        - 0: Wrist
        - 5, 9, 13, 17: Finger base knuckles

    Returns:
        bool: True if doing a peace sign, False otherwise.
    """

    # Get finger tips and knuckles
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    middle_tip = hand_landmarks.landmark[12]
    ring_tip = hand_landmarks.landmark[16]
    pinky_tip = hand_landmarks.landmark[20]

    # Get knuckles (MCP joints)
    index_mcp = hand_landmarks.landmark[5]
    middle_mcp = hand_landmarks.landmark[9]
    ring_mcp = hand_landmarks.landmark[13]
    pinky_mcp = hand_landmarks.landmark[17]

    # Check if index and middle fingers are extended (tip y < knuckle y)
    index_extended = index_tip.y < index_mcp.y
    middle_extended = middle_tip.y < middle_mcp.y

    # Check if ring and pinky are folded (tip y > knuckle y)
    ring_folded = ring_tip.y > ring_mcp.y
    pinky_folded = pinky_tip.y > pinky_mcp.y

    # Peace sign: index and middle extended, ring and pinky folded
    return index_extended and middle_extended and ring_folded and pinky_folded

def is_thumbs_up(hand_landmarks):
    """
    Detect thumbs up gesture.

    Key indicators:
    - Thumb extended upward (tip above thumb base)
    - Other fingers curled down (tips below their bases)

    Args:
        hand_landmarks:
        - 4: Thumb tip
        - 3: Thumb IP joint
        - 2: Thumb MCP joint
        - 8, 12, 16, 20: Other finger tips
        - 5, 9, 13, 17: Other finger MCP joints

    Returns:
        bool: True if doing a thumbs up, False otherwise.
    """

    # Thumb landmarks
    thumb_tip = hand_landmarks.landmark[4]
    thumb_ip = hand_landmarks.landmark[3]
    thumb_mcp = hand_landmarks.landmark[2]

    # Other fingers
    index_tip = hand_landmarks.landmark[8]
    middle_tip = hand_landmarks.landmark[12]
    ring_tip = hand_landmarks.landmark[16]
    pinky_tip = hand_landmarks.landmark[20]

    index_mcp = hand_landmarks.landmark[5]
    middle_mcp = hand_landmarks.landmark[9]
    ring_mcp = hand_landmarks.landmark[13]
    pinky_mcp = hand_landmarks.landmark[17]

    # Check if thumb is extended (tip is above IP joint, which is above MCP)
    thumb_extended = thumb_tip.y < thumb_ip.y < thumb_mcp.y

    # Check if other fingers are curled (tips not extended upward)
    index_curled = index_tip.y > index_mcp.y - 0.05
    middle_curled = middle_tip.y > middle_mcp.y - 0.05
    ring_curled = ring_tip.y > ring_mcp.y - 0.05
    pinky_curled = pinky_tip.y > pinky_mcp.y - 0.05

    # Thumbs up: thumb extended, other fingers curled
    return thumb_extended and index_curled and middle_curled and ring_curled and pinky_curled

def is_open_palms(hand_landmarks):
    """
    Detect open palm gesture - all fingers stretched out.

    Key indicators:
    - All finger tips are extended (above their MCP joints)
    - Fingers are spread apart

    Args:
        hand_landmarks:
        - 4: Thumb tip
        - 8: Index finger tip
        - 12: Middle finger tip
        - 16: Ring finger tip
        - 20: Pinky tip
        - 2, 5, 9, 13, 17: MCP joints (knuckles)

    Returns:
        bool: True if doing an open palm, False otherwise.
    """

    # Finger tips
    thumb_tip = hand_landmarks.landmark[4]
    index_tip = hand_landmarks.landmark[8]
    middle_tip = hand_landmarks.landmark[12]
    ring_tip = hand_landmarks.landmark[16]
    pinky_tip = hand_landmarks.landmark[20]

    # MCP joints (knuckles)
    thumb_mcp = hand_landmarks.landmark[2]
    index_mcp = hand_landmarks.landmark[5]
    middle_mcp = hand_landmarks.landmark[9]
    ring_mcp = hand_landmarks.landmark[13]
    pinky_mcp = hand_landmarks.landmark[17]

    # Wrist for reference
    wrist = hand_landmarks.landmark[0]

    # Check if all fingers are extended (tips above knuckles)
    # Using a small tolerance for natural hand position
    EXTENSION_TOLERANCE = 0.02

    thumb_extended = thumb_tip.y < thumb_mcp.y + EXTENSION_TOLERANCE
    index_extended = index_tip.y < index_mcp.y - EXTENSION_TOLERANCE
    middle_extended = middle_tip.y < middle_mcp.y - EXTENSION_TOLERANCE
    ring_extended = ring_tip.y < ring_mcp.y - EXTENSION_TOLERANCE
    pinky_extended = pinky_tip.y < pinky_mcp.y - EXTENSION_TOLERANCE

    # All fingers should be extended
    all_extended = (thumb_extended and index_extended and middle_extended
                    and ring_extended and pinky_extended)

    # Optional: Check if fingers are spread apart (x-distance between fingers)
    fingers_spread = (abs(index_tip.x - middle_tip.x) > 0.02 and
                     abs(middle_tip.x - ring_tip.x) > 0.02)

    return all_extended and fingers_spread

def main():
    """
    Main application loop.

    This function:
    1. Loads the meme images
    2. Initializes the webcam
    3. Creates display windows
    4. Runs the main detection loop
    5. Handles cleanup on exit
    """

    # ==========================================
    # =  STEP 1: Load and prepare meme images  =
    # ==========================================

    print("=" * 60)
    print("Tongue Detection Meme Display")
    print("=" * 60)

    # Check if required image files exist
    default = os.path.join('images', 'default.png')
    tonge_out = os.path.join('images', 'tongue_out.png')
    smile = os.path.join('images', 'smile.png')
    peace = os.path.join('images', 'peace.png')
    thumbs_up = os.path.join('images', 'double_thumbs_up.png')
    open_palms = os.path.join('images', 'open_palms.png')

    if not os.path.exists(default):
        print(f"\n[ERROR] {default} not found!")
        print("Please add this image to the images/ directory.")
        print("This image is displayed when tongue is NOT out.")
        return

    if not os.path.exists(tonge_out):
        print(f"\n[ERROR] {tonge_out} not found!")
        print("Please add this image to the images/ directory.")
        print("This image is displayed when tongue IS out.")
        return

    if not os.path.exists(smile):
        print(f"\n[ERROR] {smile} not found!")
        print("Please add this image to the images/ directory.")
        print("This image is displayed when tongue IS out.")
        return

    if not os.path.exists(peace):
        print(f"\n[ERROR] {peace} not found!")
        print("Please add this image to the images/ directory.")
        print("This image is displayed when tongue IS out.")
        return

    if not os.path.exists(thumbs_up):
        print(f"\n[ERROR] {thumbs_up} not found!")
        print("Please add this image to the images/ directory.")
        print("This image is displayed when showing thumbs up.")
        return

    if not os.path.exists(open_palms):
        print(f"\n[ERROR] {open_palms} not found!")
        print("Please add this image to the images/ directory.")
        print("This image is displayed when showing open palm.")
        return

    # Load images using OpenCV (images are loaded in BGR format)
    default = cv2.imread(default)
    tongue_out = cv2.imread(tonge_out)
    smile = cv2.imread(smile)
    peace = cv2.imread(peace)
    thumbs_up = cv2.imread(thumbs_up)
    open_palms = cv2.imread(open_palms)

    # Verify images loaded successfully
    if default is None or tongue_out is None or smile is None or peace is None or thumbs_up is None or open_palms is None:
        print("\n[ERROR] Could not load meme images.")
        print("Please check that the files are valid PNG images.")
        return

    print("[OK] Meme images loaded successfully!")

    # Resize images to fit the output window
    # This ensures consistent display regardless of original image size
    default = cv2.resize(default, (WINDOW_WIDTH, WINDOW_HEIGHT))
    tongue_out = cv2.resize(tongue_out, (WINDOW_WIDTH, WINDOW_HEIGHT))
    smile = cv2.resize(smile, (WINDOW_WIDTH, WINDOW_HEIGHT))
    peace = cv2.resize(peace, (WINDOW_WIDTH, WINDOW_HEIGHT))
    thumbs_up = cv2.resize(thumbs_up, (WINDOW_WIDTH, WINDOW_HEIGHT))
    open_palms = cv2.resize(open_palms, (WINDOW_WIDTH, WINDOW_HEIGHT))

    # ===============================
    # =  STEP 2: Initialize webcam  =
    # ===============================

    # Open the default webcam (index 0)
    # If you have multiple cameras, try changing 0 to 1, 2, etc.
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("\n[ERROR] Could not open webcam.")
        print("Please check:")
        print("  - Webcam is connected")
        print("  - No other application is using the webcam")
        print("  - Webcam permissions are enabled")
        return

    # Set webcam resolution (may not match exactly depending on hardware)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WINDOW_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WINDOW_HEIGHT)

    print("[OK] Webcam initialized successfully!")

    # ====================================
    # =  STEP 3: Create display windows  =
    # ====================================

    # Create two windows: one for camera input, one for meme output
    cv2.namedWindow('Camera Input', cv2.WINDOW_NORMAL)
    cv2.namedWindow('Meme Output', cv2.WINDOW_NORMAL)

    # Set window sizes
    cv2.resizeWindow('Camera Input', WINDOW_WIDTH, WINDOW_HEIGHT)
    cv2.resizeWindow('Meme Output', WINDOW_WIDTH, WINDOW_HEIGHT)

    print("\n" + "=" * 60)
    print("[OK] Application started successfully!")
    print("=" * 60)
    print("\n[CAMERA] Windows opened")
    print("[IMAGES] Windows opened")
    print("[QUIT] Press 'q' to quit\n")

    # Default state - start with normal apple image
    current_meme = default.copy()

    # =================================
    # =  STEP 4: Main detection loop  =
    # =================================

    while True:
        # Read a frame from the webcam
        ret, frame = cap.read()

        # Check if frame was captured successfully
        if not ret:
            print("\n[ERROR] Could not read frame from webcam.")
            break

        # Flip frame horizontally for mirror effect (makes it easier to use)
        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (WINDOW_WIDTH, WINDOW_HEIGHT))
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process face and hand detection
        face_results = face_mesh.process(rgb_frame)
        hand_results = hands.process(rgb_frame)

        # Detect face landmarks
        if face_results.multi_face_landmarks:
            for face_landmarks in face_results.multi_face_landmarks:
                h, w, _ = frame.shape
                points = np.array([(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark])
                x, y, w_box, h_box = cv2.boundingRect(points)
                cv2.rectangle(frame, (x, y), (x + w_box, y + h_box), (255, 0, 0), 2)

                # Calculate measurements for display
                # Mouth width and height
                left_corner = face_landmarks.landmark[61]
                right_corner = face_landmarks.landmark[291]
                upper_lip = face_landmarks.landmark[13]
                lower_lip = face_landmarks.landmark[14]

                mouth_width = np.linalg.norm(
                    np.array([left_corner.x, left_corner.y]) - np.array([right_corner.x, right_corner.y])
                )
                mouth_height = np.linalg.norm(
                    np.array([upper_lip.x, upper_lip.y]) - np.array([lower_lip.x, lower_lip.y])
                )
                mouth_ratio = mouth_width / mouth_height if mouth_height > 0 else 0

                # Eye opening measurements
                left_eye_top = face_landmarks.landmark[159]
                left_eye_bottom = face_landmarks.landmark[145]
                left_eye_opening = abs(left_eye_top.y - left_eye_bottom.y)

                # Add label with measurements in the top-left corner of the box
                label = f"Face | MW:{mouth_width:.2f} MH:{mouth_height:.3f}"
                cv2.putText(frame, label, (x, y - 30 if y - 30 > 10 else y + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

                # Add second line with ratio and eye info
                label2 = f"Ratio:{mouth_ratio:.2f} | LEye:{left_eye_opening:.3f}"
                cv2.putText(frame, label2, (x, y - 10 if y - 10 > 10 else y + 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)

                if is_tongue_out(face_landmarks):
                    current_meme = tongue_out.copy()
                    cv2.putText(frame, "TONGUE OUT", (x, y + h_box + 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                elif is_smiling(face_landmarks):
                    current_meme = smile.copy()
                    cv2.putText(frame, "SMILING", (x, y + h_box + 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                else:
                    current_meme = default.copy()
                    cv2.putText(frame, "DEFAULT", (x, y + h_box + 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        else:
            current_meme = default.copy()
            cv2.putText(frame, "No face detected", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Detect hand landmarks and gestures
        if hand_results.multi_hand_landmarks:
            thumbs_up_count = 0
            open_palms_count = 0

            for idx, hand_landmarks in enumerate(hand_results.multi_hand_landmarks):
                h, w, _ = frame.shape
                hand_points = np.array([(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks.landmark])
                hx, hy, hw_box, hh_box = cv2.boundingRect(hand_points)
                cv2.rectangle(frame, (hx, hy), (hx + hw_box, hy + hh_box), (0, 255, 0), 2)

                # Calculate hand measurements
                # Distance from wrist to middle finger tip
                wrist = hand_landmarks.landmark[0]
                middle_tip = hand_landmarks.landmark[12]
                hand_length = np.linalg.norm(
                    np.array([wrist.x, wrist.y]) - np.array([middle_tip.x, middle_tip.y])
                )

                # Thumb tip position
                thumb_tip = hand_landmarks.landmark[4]
                index_tip = hand_landmarks.landmark[8]
                thumb_index_dist = np.linalg.norm(
                    np.array([thumb_tip.x, thumb_tip.y]) - np.array([index_tip.x, index_tip.y])
                )

                # Add label with measurements
                label = f"Hand #{idx+1} | Len:{hand_length:.2f}"
                cv2.putText(frame, label, (hx, hy - 30 if hy - 30 > 10 else hy + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                label2 = f"T-I Dist:{thumb_index_dist:.2f}"
                cv2.putText(frame, label2, (hx, hy - 10 if hy - 10 > 10 else hy + 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                if is_thumbs_up(hand_landmarks):
                    thumbs_up_count += 1
                elif is_open_palms(hand_landmarks):
                    open_palms_count += 1

                # Check for peace sign
                elif is_peace_sign(hand_landmarks):
                    current_meme = peace.copy()
                    cv2.putText(frame, "PEACE SIGN", (hx, hy + hh_box + 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            # Check for double thumbs up (both hands showing thumbs up)
            if thumbs_up_count == 2:
                current_meme = thumbs_up.copy()
                cv2.putText(frame, "DOUBLE THUMBS UP", (hx, hy + hh_box + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            if open_palms_count == 2:
                current_meme = open_palms.copy()
                cv2.putText(frame, "OPEN PALMS", (hx, hy + hh_box + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.imshow('Camera Input', frame)
        cv2.imshow('Meme Output', current_meme)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[QUIT] Quitting application...")
            break

    # ==============================
    # =  STEP 5: Exit              =
    # ==============================

    # Release webcam
    cap.release()

    # Close all OpenCV windows
    cv2.destroyAllWindows()

    # Close MediaPipe Face Mesh and Hands
    face_mesh.close()
    hands.close()

    print("[OK] Application closed successfully.")
    print("Thanks for using Tongue Detection Meme Display!\n")

if __name__ == "__main__":
    main()
