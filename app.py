import streamlit as st
import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

st.title("🚨 Detector de Fadiga com MediaPipe")

# Configuração do limiar
EYE_AR_THRESH = st.sidebar.slider("Limiar de EAR (fadiga)", 0.15, 0.35, 0.23, 0.01)

mp_face_mesh = mp.solutions.face_mesh

# Função para calcular EAR
def eye_aspect_ratio(landmarks, eye_indices):
    p = np.array([(landmarks[i].x, landmarks[i].y) for i in eye_indices])
    A = np.linalg.norm(p[1] - p[5])
    B = np.linalg.norm(p[2] - p[4])
    C = np.linalg.norm(p[0] - p[3])
    return (A + B) / (2.0 * C)

# Entrada: câmera
img_file = st.camera_input("📷 Capture uma foto")

if img_file is not None:
    image = Image.open(img_file).convert("RGB")
    frame = np.array(image)

    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1) as face_mesh:
        results = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Índices dos olhos no modelo MediaPipe (468 pontos)
                left_eye_idx = [33, 160, 158, 133, 153, 144]
                right_eye_idx = [362, 385, 387, 263, 373, 380]

                leftEAR = eye_aspect_ratio(face_landmarks.landmark, left_eye_idx)
                rightEAR = eye_aspect_ratio(face_landmarks.landmark, right_eye_idx)
                ear = (leftEAR + rightEAR) / 2.0

                if ear < EYE_AR_THRESH:
                    st.error(f"🚨 FADIGA DETECTADA! EAR: {ear:.3f}")
                    st.markdown(
                        """
                        <audio autoplay loop>
                        <source src="https://www.soundjay.com/misc/sounds/siren-01.wav" type="audio/wav">
                        </audio>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    st.success(f"✅ Alerta! EAR: {ear:.3f}")
        else:
            st.info("Nenhum rosto detectado.")