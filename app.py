from __future__ import annotations

import base64
import io
import os
import time
import tempfile
from threading import Lock
from typing import Any
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from huggingface_hub import InferenceClient
import cv2
import av
import numpy as np
from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration

APP_TITLE = "Computer Vision Studio"
MAX_UPLOAD_MB = 10
MAX_VIDEO_MB = 50

DEFAULT_MODELS = {
    "Object Detection": "facebook/detr-resnet-50",
    "Image Classification": "google/vit-base-patch16-224",
    "Image Segmentation": "facebook/detr-resnet-50-panoptic",
    "Image Captioning": "Salesforce/blip-image-captioning-base",
    "Visual Question Answering": "dandelin/vilt-b32-finetuned-vqa",
    "Zero-Shot Image Classification": "openai/clip-vit-large-patch14",
}

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
:root { --gold: #d6ad60; }
.stApp { background: #0b0d10; color: #f4f4f4; }
[data-testid="stSidebar"] { background: #11151b; border-right: 1px solid #292d34; }
h1, h2, h3 { letter-spacing: -0.025em; }
.hero {
  padding: 1.4rem 1.6rem; border: 1px solid #34302a; border-radius: 18px;
  background: linear-gradient(115deg, #171a20 0%, #211d16 100%);
  margin-bottom: 1.2rem;
}
.hero-kicker { color: #d6ad60; text-transform: uppercase; letter-spacing: .16em;
  font-size: .72rem; font-weight: 700; }
.hero h1 { margin: .35rem 0 .3rem 0; font-size: 2.25rem; }
.hero p { color: #b9bec7; margin: 0; }
div[data-testid="stMetric"] { background: #141920; border: 1px solid #2b313a;
  padding: 14px; border-radius: 12px; }
.stButton > button[kind="primary"] { background: #c49a50; color: #101010;
  border: 0; font-weight: 700; }
.small-note { color: #9da5b1; font-size: .83rem; }
</style>
""", unsafe_allow_html=True)


def get_token() -> str | None:
    token = None
    try:
        token = st.secrets.get("HF_TOKEN")
    except Exception:
        token = None
    return token or os.getenv("HF_TOKEN") or None


def get_client() -> InferenceClient:
    token = get_token()
    if not token:
        raise RuntimeError(
            "Hugging Face token is missing. Add HF_TOKEN in Streamlit "
            "Secrets or as an environment variable. See README.md."
        )
    return InferenceClient(token=token, timeout=90)


def load_uploaded_image(uploaded_file) -> tuple[Image.Image, bytes]:
    raw = uploaded_file.getvalue()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"Image is larger than {MAX_UPLOAD_MB} MB.")
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    if image.width * image.height > 25_000_000:
        raise ValueError("Image dimensions are too large. Please use an image under 25 megapixels.")
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return image, buffer.getvalue()


def normalize_box(box: Any) -> dict:
    if hasattr(box, "model_dump"):
        box = box.model_dump()
    elif not isinstance(box, dict):
        box = vars(box)
    return box


def draw_detections(image: Image.Image, detections: list, threshold: float) -> Image.Image:
    result = image.copy()
    draw = ImageDraw.Draw(result)
    width, height = result.size
    for item in detections:
        if hasattr(item, "model_dump"):
            item = item.model_dump()
        elif not isinstance(item, dict):
            item = vars(item)
        score = float(item.get("score", 0))
        if score < threshold:
            continue
        box = normalize_box(item.get("box", {}))
        x1 = int(float(box.get("xmin", 0)))
        y1 = int(float(box.get("ymin", 0)))
        x2 = int(float(box.get("xmax", 0)))
        y2 = int(float(box.get("ymax", 0)))
        x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
        y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
        label = f"{item.get('label', 'object')} {score:.0%}"
        draw.rectangle((x1, y1, x2, y2), outline="#e5b85c", width=max(2, width // 350))
        draw.text((x1 + 3, max(0, y1 - 18)), label, fill="#101010",
                  stroke_width=2, stroke_fill="#e5b85c")
    return result


def mask_to_image(mask_value: Any) -> Image.Image | None:
    if isinstance(mask_value, Image.Image):
        return mask_value.convert("L")
    if isinstance(mask_value, bytes):
        try:
            return Image.open(io.BytesIO(mask_value)).convert("L")
        except Exception:
            return None
    if isinstance(mask_value, str):
        try:
            value = mask_value
            if value.startswith("data:") and "," in value:
                value = value.split(",", 1)[1]
            decoded = base64.b64decode(value)
            return Image.open(io.BytesIO(decoded)).convert("L")
        except Exception:
            return None
    return None


def model_input(label: str, key: str) -> str:
    return st.text_input(
        "Hugging Face model ID",
        value=DEFAULT_MODELS[label],
        key=key,
        help="You can replace this with another compatible model ID from Hugging Face.",
    ).strip()


def show_error(error: Exception) -> None:
    message = str(error)
    st.error("The model request did not complete.")
    st.code(message[:1800])
    st.info(
        "Check that HF_TOKEN is valid, the model supports this task, "
        "and the Hugging Face Inference Provider currently serves that model. "
        "Some free models may be paused, rate-limited, gated, or unavailable."
    )


def run_detection(client, image_bytes, image, model, threshold):
    with st.spinner("Running object detection..."):
        output = client.object_detection(image_bytes, model=model, threshold=threshold)
    rows = []
    for item in output:
        data = item.model_dump() if hasattr(item, "model_dump") else (
            item if isinstance(item, dict) else vars(item)
        )
        box = normalize_box(data.get("box", {}))
        rows.append({
            "Label": data.get("label", "object"),
            "Confidence": round(float(data.get("score", 0)), 4),
            "X min": box.get("xmin"), "Y min": box.get("ymin"),
            "X max": box.get("xmax"), "Y max": box.get("ymax"),
        })
    st.image(draw_detections(image, output, threshold), caption="Detection results", use_container_width=True)
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.download_button("Download detections CSV", pd.DataFrame(rows).to_csv(index=False).encode("utf-8"),
                           "detections.csv", "text/csv")
    else:
        st.warning("No objects were returned by this model.")



def annotate_video_frame(client, frame_bgr, model: str, threshold: float):
    """Run HF object detection on one BGR video frame and return annotated BGR."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil_image.save(buf, format="JPEG", quality=85)
    detections = client.object_detection(buf.getvalue(), model=model, threshold=threshold)
    annotated = draw_detections(pil_image, detections, threshold)
    return cv2.cvtColor(np.array(annotated), cv2.COLOR_RGB2BGR), detections


def process_uploaded_video(client, uploaded_video, model: str, threshold: float,
                           sample_interval: int, max_frames: int):
    """Sample an uploaded video, annotate frames, and return an MP4 path.

    Both temporary files are removed on failure. The returned output file is
    owned by the caller and must be deleted after it has been read/downloaded.
    """
    video_bytes = uploaded_video.getvalue()
    if len(video_bytes) > MAX_VIDEO_MB * 1024 * 1024:
        raise ValueError(f"Video is larger than {MAX_VIDEO_MB} MB.")
    if sample_interval < 1:
        raise ValueError("Frame sampling interval must be at least 1.")
    if max_frames < 1:
        raise ValueError("Maximum sampled frames must be at least 1.")

    suffix = Path(uploaded_video.name).suffix.lower() or ".mp4"
    if suffix not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        suffix = ".mp4"

    source_path = None
    output_path = None
    cap = None
    writer = None
    completed = False
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as source:
            source.write(video_bytes)
            source_path = source.name

        cap = cv2.VideoCapture(source_path)
        if not cap.isOpened():
            raise ValueError("Could not open this video. Try MP4, MOV or AVI.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or fps > 120:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            raise ValueError("The uploaded video has invalid dimensions.")

        output_fps = max(1.0, fps / sample_interval)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as target:
            output_path = target.name
        writer = cv2.VideoWriter(
            output_path, cv2.VideoWriter_fourcc(*"mp4v"), output_fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError("Could not initialize MP4 video writer in this environment.")

        frame_index = 0
        processed = 0
        progress = st.progress(0.0, text="Preparing video...")
        preview_slot = st.empty()
        while processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % sample_interval == 0:
                annotated, _ = annotate_video_frame(client, frame, model, threshold)
                writer.write(annotated)
                processed += 1
                preview_slot.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    caption=f"Processed sample {processed}",
                    use_container_width=True,
                )
                if total_frames > 0:
                    progress.progress(
                        min(frame_index / total_frames, 1.0),
                        text=f"Processing frame {frame_index + 1} of {total_frames}...",
                    )
            frame_index += 1
        progress.progress(1.0, text=f"Finished: {processed} sampled frames processed.")
        if processed == 0:
            raise ValueError("No video frames could be processed.")
        completed = True
        return output_path, processed
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if source_path:
            try:
                os.unlink(source_path)
            except OSError:
                pass
        if not completed and output_path:
            try:
                os.unlink(output_path)
            except OSError:
                pass


class LiveDetectionProcessor:
    """Throttled webcam processor; hosted inference is intentionally limited to one call/sec."""
    def __init__(self, token: str, model: str, threshold: float):
        self.client = InferenceClient(token=token, timeout=30)
        self.model = model
        self.threshold = threshold
        self.last_call = 0.0
        self.last_result = None
        self.lock = Lock()
        self.error = None

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        now = time.monotonic()
        with self.lock:
            if now - self.last_call >= 1.0:
                self.last_call = now
                try:
                    annotated, _ = annotate_video_frame(
                        self.client, image, self.model, self.threshold
                    )
                    self.last_result = annotated
                    self.error = None
                except Exception as exc:
                    self.error = str(exc)[:300]
            result = self.last_result.copy() if self.last_result is not None else image
        return av.VideoFrame.from_ndarray(result, format="bgr24")


def main():
    st.markdown("""
    <div class="hero">
      <div class="hero-kicker">AI • Vision • Analysis</div>
      <h1>Computer Vision Studio</h1>
      <p>Explore image understanding with Hugging Face models in one workspace.</p>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("## Studio")
        page = st.radio(
            "Choose a vision task",
            [
                "Overview", "Object Detection", "Image Classification",
                "Image Segmentation", "Image Captioning",
                "Visual Question Answering", "Zero-Shot Classification",
                "Video Detection", "Live Camera Detection",
            ],
        )
        st.divider()
        st.markdown("### Connection")
        if get_token():
            st.success("HF_TOKEN detected")
        else:
            st.warning("HF_TOKEN not configured")
        st.caption("Inference is performed by Hugging Face-hosted models. Usage limits may apply.")
        st.divider()
        st.caption("Computer Vision Studio • Portfolio build")

    if page == "Overview":
        st.subheader("Vision workspace")
        st.write("Upload an image and choose a task from the sidebar.")
        cols = st.columns(3)
        cards = [
            ("Object Detection", "Locate objects and draw bounding boxes."),
            ("Image Classification", "Predict the most likely image labels."),
            ("Image Segmentation", "Generate pixel-level object masks."),
            ("Image Captioning", "Generate a natural-language image description."),
            ("Visual Q&A", "Ask a question about the uploaded image."),
            ("Zero-Shot Classification", "Test custom labels without task-specific training."),
            ("Video Detection", "Run object detection on sampled frames from an uploaded video."),
            ("Live Camera Detection", "Run throttled object detection on a webcam stream."),
        ]
        for col, (title, desc) in zip(cols, cards):
            with col:
                st.markdown(f"**{title}**")
                st.caption(desc)
        st.info("Depth Estimation is intentionally excluded from this project.")
        st.warning(
            "Pose estimation and multi-object video tracking are not included in this first ZIP. "
            "They need separate model/provider validation and will be added only after a working implementation is tested."
        )
        st.markdown("### Setup")
        st.markdown("1. Create a Hugging Face account and access token.\n2. Add `HF_TOKEN` to Streamlit Secrets.\n3. Upload an image in one of the task pages.")
        return

    # Video and webcam workflows use object detection models.
    if page == "Video Detection":
        st.subheader("Video Object Detection")
        st.caption("Upload a video. The app samples frames and runs Hugging Face object detection on each sampled frame.")
        video = st.file_uploader(
            "Upload a video",
            type=["mp4", "mov", "avi", "mkv", "webm"],
            help="For a reliable first run, use a short video under 50 MB.",
        )
        model = st.text_input(
            "Hugging Face object-detection model",
            value=DEFAULT_MODELS["Object Detection"],
            key="video_det_model",
        ).strip()
        threshold = st.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05, key="video_threshold")
        sample_interval = st.select_slider(
            "Analyze every Nth frame",
            options=[1, 2, 3, 5, 10, 15],
            value=5,
            help="Higher values reduce API calls and processing time.",
        )
        max_frames = st.slider("Maximum sampled frames", 5, 120, 30, 5)
        if video and st.button("Analyze video", type="primary", use_container_width=True):
            try:
                client = get_client()
                output_path, count = process_uploaded_video(
                    client, video, model, threshold, sample_interval, max_frames
                )
                st.success(f"Processed {count} sampled frames.")
                try:
                    with open(output_path, "rb") as output_file:
                        video_bytes = output_file.read()
                    st.video(video_bytes)
                    st.download_button(
                        "Download annotated video",
                        data=video_bytes,
                        file_name="computer_vision_annotated.mp4",
                        mime="video/mp4",
                    )
                finally:
                    try:
                        os.unlink(output_path)
                    except OSError:
                        pass
            except Exception as exc:
                show_error(exc)
        st.info("Hosted inference is called for each sampled frame. Processing speed and free-tier limits depend on the model/provider.")
        return

    if page == "Live Camera Detection":
        st.subheader("Live Webcam Object Detection")
        st.caption("Allow camera access in your browser. The app sends frames to Hugging Face at a throttled rate to reduce API usage.")
        token = get_token()
        if not token:
            st.error("HF_TOKEN is missing. Configure it in Streamlit Secrets first.")
            return
        model = st.text_input(
            "Hugging Face object-detection model",
            value=DEFAULT_MODELS["Object Detection"],
            key="live_det_model",
        ).strip()
        threshold = st.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05, key="live_threshold")
        st.warning("Live detection is not frame-by-frame real-time: hosted model inference is throttled to approximately one request per second. Network latency and provider limits apply.")
        try:
            processor = LiveDetectionProcessor(token, model, threshold)
            webrtc_ctx = webrtc_streamer(
                key="live-object-detection",
                mode=WebRtcMode.SENDRECV,
                rtc_configuration=RTCConfiguration(
                    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
                ),
                video_frame_callback=processor.recv,
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )
            if webrtc_ctx.state.playing and processor.error:
                st.error(f"Inference error: {processor.error}")
        except Exception as exc:
            show_error(exc)
        st.caption("Camera access requires browser permission and HTTPS. On Streamlit Community Cloud, the browser may require a working WebRTC/STUN network path.")
        return

    st.subheader(page)
    uploaded = st.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg", "webp"],
        help=f"Maximum size: {MAX_UPLOAD_MB} MB. One image per analysis.",
    )
    if uploaded is None:
        st.info("Upload a JPG, JPEG, PNG or WEBP image to begin.")
        return

    try:
        image, image_bytes = load_uploaded_image(uploaded)
    except Exception as exc:
        st.error(str(exc))
        return

    left, right = st.columns([1, 1])
    with left:
        st.image(image, caption="Input image", use_container_width=True)
        st.caption(f"{image.width} × {image.height} pixels")
    with right:
        try:
            client = get_client()
        except Exception as exc:
            st.error(str(exc))
            st.markdown("See **README.md** for the exact setup steps.")
            return

        try:
            if page == "Object Detection":
                model = model_input(page, "det_model")
                threshold = st.slider("Confidence threshold", 0.05, 0.95, 0.35, 0.05)
                if st.button("Run object detection", type="primary", use_container_width=True):
                    run_detection(client, image_bytes, image, model, threshold)

            elif page == "Image Classification":
                model = model_input(page, "cls_model")
                top_k = st.slider("Number of predictions", 1, 10, 5)
                if st.button("Classify image", type="primary", use_container_width=True):
                    with st.spinner("Classifying image..."):
                        result = client.image_classification(image_bytes, model=model, top_k=top_k)
                    rows = []
                    for item in result:
                        data = item.model_dump() if hasattr(item, "model_dump") else (
                            item if isinstance(item, dict) else vars(item)
                        )
                        rows.append({"Label": data.get("label"), "Score": float(data.get("score", 0))})
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                    if rows:
                        st.bar_chart(pd.DataFrame(rows).set_index("Label")["Score"])

            elif page == "Image Segmentation":
                model = model_input(page, "seg_model")
                if st.button("Segment image", type="primary", use_container_width=True):
                    with st.spinner("Generating segmentation masks..."):
                        results = client.image_segmentation(image_bytes, model=model)
                    st.write(f"Returned segments: **{len(results)}**")
                    for index, item in enumerate(results):
                        data = item.model_dump() if hasattr(item, "model_dump") else (
                            item if isinstance(item, dict) else vars(item)
                        )
                        st.write(f"**{data.get('label', 'Segment')}** — score: {data.get('score', 'N/A')}")
                        mask = mask_to_image(data.get("mask"))
                        if mask is not None:
                            st.image(mask, caption=f"Mask {index + 1}", use_container_width=True)
                        else:
                            st.caption("The provider returned a mask format this preview cannot decode.")

            elif page == "Image Captioning":
                model = model_input(page, "caption_model")
                if st.button("Generate caption", type="primary", use_container_width=True):
                    with st.spinner("Generating image description..."):
                        result = client.image_to_text(image_bytes, model=model)
                    # huggingface_hub versions may return a typed output object,
                    # a dictionary, or (in older integrations) a list of outputs.
                    if isinstance(result, list):
                        result = result[0] if result else None
                    if hasattr(result, "generated_text"):
                        caption = result.generated_text
                    elif isinstance(result, dict):
                        caption = result.get("generated_text") or result.get("text")
                    else:
                        caption = str(result) if result is not None else None
                    if caption:
                        st.success(caption)
                    else:
                        st.warning("The model returned no caption.")

            elif page == "Visual Question Answering":
                model = model_input(page, "vqa_model")
                question = st.text_input("Ask a question about this image", "What is happening in this image?")
                if st.button("Answer question", type="primary", use_container_width=True):
                    with st.spinner("Analyzing image and question..."):
                        result = client.visual_question_answering(image_bytes, question, model=model)
                    if result:
                        best = result[0]
                        data = best.model_dump() if hasattr(best, "model_dump") else (
                            best if isinstance(best, dict) else vars(best)
                        )
                        st.success(data.get("answer", "No answer returned."))
                        if data.get("score") is not None:
                            st.caption(f"Model score: {float(data['score']):.3f}")
                    else:
                        st.warning("The model returned no answer.")

            elif page == "Zero-Shot Classification":
                model = st.text_input(
                    "Hugging Face model ID",
                    value="openai/clip-vit-large-patch14",
                    key="zero_model",
                ).strip()
                labels_text = st.text_area(
                    "Candidate labels (one per line)",
                    "a person\n a car\n a dog\n a building\n a landscape",
                    height=140,
                )
                labels = [line.strip() for line in labels_text.splitlines() if line.strip()]
                if st.button("Compare candidate labels", type="primary", use_container_width=True):
                    if len(labels) < 2:
                        st.warning("Enter at least two candidate labels.")
                    else:
                        with st.spinner("Comparing image with candidate labels..."):
                            result = client.zero_shot_image_classification(
                                image_bytes, candidate_labels=labels, model=model
                            )
                        rows = []
                        for item in result:
                            data = item.model_dump() if hasattr(item, "model_dump") else (
                                item if isinstance(item, dict) else vars(item)
                            )
                            rows.append({"Candidate": data.get("label"), "Score": float(data.get("score", 0))})
                        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
                        if rows:
                            st.bar_chart(pd.DataFrame(rows).set_index("Candidate")["Score"])
        except Exception as exc:
            show_error(exc)


if __name__ == "__main__":
    main()
