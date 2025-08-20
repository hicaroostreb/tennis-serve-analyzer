# Tennis Serve Analyzer Pro

An advanced biomechanical analysis tool for tennis serves, using MediaPipe and computer vision.

## Features
- High-precision pose detection with Kalman filtering.
- In-depth biomechanical analysis (angles, velocities).
- Interactive HTML reports with Plotly.
- Modular and configurable architecture.

## Setup

1.  **Create a virtual environment:**
    ```bash
    python -m venv tennis_env
    source tennis_env/bin/activate  # Linux/Mac
    # tennis_env\Scripts\activate  # Windows
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  Place your videos in the `data/input` directory.
2.  Run the main application:
    ```bash
    python main.py
    ```
3.  Follow the on-screen instructions to select a video for analysis.
4.  Find the processed video in `data/output` and the detailed report in `data/reports`.
