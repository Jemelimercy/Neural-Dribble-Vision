# Neural-Dribble-Vision 🎾

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10.0-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.14-007f7f?style=for-the-badge&logo=google&logoColor=white)](https://mediapipe.dev/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26.4-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)

**Neural-Dribble-Vision** is a high-performance computer vision application that merges real-time hand gesture tracking with a custom physics engine. Users can interact with a virtual tennis ball, dribbling it against the "ground" of their camera feed or catching it mid-air using a fist gesture.



---

## 🚀 Key Features

* **🧠 Neural Interaction:** Powered by MediaPipe for sub-millisecond hand landmark tracking.
* **🎾 Advanced Physics:** 95% elastic ground collision, gravity simulation, and air friction.
* **✂️ AI Background Removal:** Integrated `rembg` (U2-Net) to strip asset backgrounds on the fly.
* **✊ Gesture Command:** * **Open Palm:** Dribble/Slap mechanics.
    * **Closed Fist:** Kinetic Lock (Freezes ball and attaches it to the palm).
* **🖼️ Boundary Enforcement:** Ball is hardware-locked to the camera resolution to prevent clipping.

---

## 🛠️ Tech Stack & Libraries

| Library | Version | Purpose |
| :--- | :--- | :--- |
| **MediaPipe** | 0.10.14 | Hand Landmark & Gesture Detection |
| **OpenCV** | 4.10.0.84 | Real-time Image Processing & Rendering |
| **Rembg** | 2.0.72 | AI-based Background Removal |
| **NumPy** | 1.26.4 | Vectorized Physics Calculations |
| **Pillow** | 12.1.0 | Image Asset Management |

---

## 📦 Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/Jemelimercy/Neural-Dribble-Vision.git](https://github.com/Jemelimercy/Neural-Dribble-Vision.git)
   cd Neural-Dribble-Vision

   2. Set up Virtual Environment (Python 3.11):
   python -m venv venv
.\venv\Scripts\activate

3. Install Dependencies:
pip install opencv-python==4.10.0.84 mediapipe==0.10.14 numpy==1.26.4 rembg[cpu] pillow

🎮 How to Play
Place your Tennis Ball.png in the root folder.

Run python main.py.

Dribble: Move your open hand down toward the ball to slap it against the floor.

Catch: Close your hand into a fist to freeze the ball.

Release: Open your fist to drop the ball back into gravity mode.