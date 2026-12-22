# MediaPipe Face Landmarker

The Avatar worker embeds the unmodified `face_landmarks_detector.tflite` from
[Google's Face Landmarker float16 v1 bundle](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task).
The [model card](https://huggingface.co/litert-community/MediaPipe-FaceLandmarker)
identifies the license as [Apache 2.0](LICENSE-APACHE). The model weighs
2,553,590 bytes and its SHA-256 digest is
`c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5`.

This model runs locally during pack generation. The browser receives only
the selected frames and playback data.
