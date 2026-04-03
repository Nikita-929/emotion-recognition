# Emotion Recognition Dashboard

This project is a full-stack emotion recognition system with a Next.js frontend and a FastAPI backend. It captures live webcam input in the browser, performs local face detection, sends cropped face frames to the backend, and returns emotion labels with valence-arousal scores for real-time visualization.

## Core Functionality

- Captures live webcam and microphone input from the browser.
- Detects faces locally in the frontend using face-api.js.
- Crops the detected face and streams image frames to the backend through WebSocket.
- Runs backend facial emotion inference using a locally stored transformer-based image classification model.
- Maps predicted emotions to valence and arousal coordinates for affective computing visualization.
- Displays the current emotional state on a live valence-arousal plane.

## Features

- Real-time webcam feed with face bounding box overlay.
- Live emotion badge showing the current emotion label, valence, and arousal values.
- Interactive valence-arousal plane to visualize emotional state in continuous space.
- Audio waveform rendering for live microphone activity feedback.
- REST prediction endpoint for image-based emotion inference.
- WebSocket endpoint for low-latency streaming emotion updates.
- Offline local model loading for backend inference.
- Modular backend folders for preprocessing, inference, realtime handling, utilities, and model loading.

## Prerequisites

Before running this project, ensure you have the following installed on your system:

### System Requirements
- **Python 3.8+** (for backend)
- **Node.js 18+** (for frontend)
- **npm or yarn** (Node.js package manager)
- **Webcam** (for live emotion detection)
- **Microphone** (optional, for audio input)

### Backend Dependencies
- PyTorch and TorchVision
- Hugging Face Transformers
- MediaPipe (for face detection)
- NumPy, SciPy, Pillow
- FastAPI and Uvicorn
- OpenCV, Librosa (for audio processing)
- (See `backend/requirements.txt` for full list)

### Frontend Dependencies
- Next.js 16+
- React 19+
- face-api.js (for local face detection)
- Tailwind CSS (for styling)
- (See `frontend/package.json` for full list)

## How to Run

### 1. Backend Setup

#### Step 1: Navigate to the backend directory
```bash
cd backend
```

#### Step 2: Create a Python virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

#### Step 3: Install dependencies
```bash
pip install -r requirements.txt
```

#### Step 4: Configure the backend (optional)
Update `config/config.yaml` if needed for custom settings like model paths or inference parameters.

#### Step 5: Run the FastAPI server
```bash
python main.py
```
The backend will start on `http://localhost:8000`. API documentation is available at `http://localhost:8000/docs`.

### 2. Frontend Setup

#### Step 1: Open a new terminal and navigate to the frontend directory
```bash
cd frontend
```

#### Step 2: Install dependencies
```bash
npm install
# or
yarn install
```

#### Step 3: Run the development server
```bash
npm run dev
# or
yarn dev
```
The frontend will start on `http://localhost:3000`.

### 3. Access the Application

1. Open your browser and navigate to `http://localhost:3000`
2. Allow camera and microphone permissions when prompted
3. The application will begin capturing webcam input and detecting emotions in real-time
4. View the emotion label, valence-arousal scores, and interactive visualization in the dashboard

### Production Build (Frontend)

To create an optimized production build:
```bash
npm run build
npm run start
```

## Troubleshooting

- **Backend won't start**: Ensure Python 3.8+ is installed and all dependencies in `requirements.txt` are installed correctly.
- **Frontend won't load models**: Check that the model files in `frontend/public/models/` are present and accessible.
- **WebSocket connection fails**: Ensure the backend is running on `localhost:8000` and the frontend is configured to connect to the correct address.
- **Camera/Microphone access denied**: Check browser permissions for camera and microphone access.
- **Slow inference**: For better performance, use a GPU-enabled PyTorch installation (`torch` with CUDA support).

## Project Structure

```text
full_Stack/
├── backend/
│   ├── api/                 # API-related endpoint definitions
│   ├── config/              # Configuration files
│   ├── inference/           # Audio, visual, and fusion inference pipelines
│   ├── models/              # Local model files and model definitions
│   ├── preprocessing/       # Audio and face preprocessing utilities
│   ├── realtime/            # Realtime application modules
│   ├── utils/               # Helper utilities and visualization helpers
│   ├── main.py              # FastAPI app with REST and WebSocket endpoints
│   ├── models_loader.py     # Facial emotion model loading and prediction logic
│   └── requirements.txt     # Backend dependencies
├── frontend/
│   ├── public/models/       # face-api.js model assets used in the browser
│   ├── src/app/             # Next.js app router entry files
│   ├── src/components/      # UI components, context, and WebSocket hook
│   ├── package.json         # Frontend scripts and dependencies
│   └── tsconfig.json        # TypeScript configuration
└── README.md                # Project overview and documentation
```

## Future Scope

- Integrate the existing audio inference pipeline into the active realtime flow.
- Enable true multimodal emotion fusion by combining facial and audio predictions.
- Add model confidence, session summaries, and analytics history.
- Improve WebSocket resilience, reconnect handling, and latency reporting.
- Support recording, exporting, and reviewing emotion timelines.
- Add deployment-ready environment configuration for production frontend-backend communication.
- Expand testing coverage for API, WebSocket streaming, and frontend state synchronization.
