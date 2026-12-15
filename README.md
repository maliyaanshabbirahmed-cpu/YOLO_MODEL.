# Computer Vision Studio

A Streamlit portfolio application that uses Hugging Face Inference for image understanding.

## Included in this first build

1. Object detection — labels, confidence scores, bounding boxes, CSV export.
2. Image classification — top-k predicted labels and scores.
3. Image segmentation — displays returned segmentation masks when the provider returns a decodable mask.
4. Image captioning — generates a natural-language description.
5. Visual question answering — asks questions about an image.
6. Zero-shot image classification — compares an image against user-provided labels.
7. Video object detection — samples frames from an uploaded video, annotates them, and exports an MP4.
8. Live webcam object detection — runs throttled hosted inference on a browser webcam stream.

**Depth Estimation is excluded.** Pose estimation and multi-object identity tracking are not included in this build.

### Video and live camera notes

- Video analysis samples frames rather than sending every frame. This controls inference cost and processing time. Uploaded videos are limited to 50 MB.
- Live webcam inference is throttled to approximately one Hugging Face request per second. It is not guaranteed low-latency real-time detection.
- WebRTC camera access requires browser permission, HTTPS, and a network path that allows WebRTC/STUN traffic.
- Hosted inference may be rate-limited or unavailable on free tiers. Short videos and small image dimensions are recommended.

## Requirements

- Python 3.10 or 3.11 recommended.
- A Hugging Face account and User Access Token.
- Internet connection for hosted inference.
- Hosted inference availability, model support, rate limits and free credits depend on Hugging Face and the selected provider.

A Hugging Face model being public does **not** guarantee unlimited free hosted inference. Some models may be unavailable, gated, paused, rate-limited, or require a provider-specific entitlement.

## Run locally

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Set your token.

PowerShell (current terminal only):

```powershell
$env:HF_TOKEN="hf_your_token_here"
```

Command Prompt (current terminal only):

```cmd
set HF_TOKEN=hf_your_token_here
```

Run:

```bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a new public or private GitHub repository.
2. Upload the project files while preserving the `.streamlit` folder.
3. Open Streamlit Community Cloud and deploy the repository.
4. Select `app.py` as the main file.
5. In the app's **Advanced settings / Secrets**, add:

```toml
HF_TOKEN = "hf_your_token_here"
```

6. Save and allow the app to restart.

Never commit your real token to GitHub. `.gitignore` excludes local secrets.

## Model defaults

| Feature | Default model |
|---|---|
| Object detection | `facebook/detr-resnet-50` |
| Image classification | `google/vit-base-patch16-224` |
| Image segmentation | `facebook/detr-resnet-50-panoptic` |
| Image captioning | `Salesforce/blip-image-captioning-base` |
| Visual question answering | `dandelin/vilt-b32-finetuned-vqa` |
| Zero-shot image classification | `openai/clip-vit-large-patch14` |

Model IDs are editable in the interface. A model must support the selected task and be available through the Hugging Face Inference Provider used for the request.

## Validation performed for this ZIP

- Python syntax compilation passed in the build environment.
- Verified that the `pathlib.Path` import required by video filename handling is present.
- Corrected image-caption output handling to support the typed Hugging Face output as well as older list/dictionary-shaped results.
- Added video size and sampling-parameter validation.
- Added cleanup for temporary input/output video files when processing fails.

These are local code checks, not live end-to-end inference tests. The six hosted image models, video inference, and webcam streaming still need to be tested with your own Hugging Face token and a browser with camera access. Hosted provider availability cannot be guaranteed by the ZIP.

## Troubleshooting

- **Missing token:** Set `HF_TOKEN` locally or in Streamlit Secrets.
- **401 / 403:** Check the token and whether the model is gated.
- **404 / task error:** The model may not support that task or may not be served by the selected provider. Try another compatible model.
- **503 / model loading:** The model may be loading or temporarily unavailable. Retry later.
- **429:** Rate limit or free-credit limit reached. Wait or review your Hugging Face account usage.
- **Timeout:** Try a smaller image or retry later.

## Project limitations

This ZIP is a tested starter structure, not a guarantee that every third-party hosted model will be online at every moment. The application includes input validation and readable error messages, but live inference must be tested with your own Hugging Face token and chosen models before public launch.

## License

Check each model's individual Hugging Face model card and license before commercial use or redistribution.
