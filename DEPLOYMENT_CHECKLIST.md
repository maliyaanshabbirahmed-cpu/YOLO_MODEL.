# Deployment checklist

1. Push the contents of this folder to a GitHub repository. Keep `.streamlit/config.toml` in place.
2. In Streamlit Community Cloud, select `app.py` as the entry point.
3. Add this secret in the app settings (replace the value with your own token):

   ```toml
   HF_TOKEN = "hf_your_token_here"
   ```

4. Deploy and check that the sidebar reports `HF_TOKEN detected`.
5. Test each image task with a small JPG/PNG image: object detection, image classification, image segmentation, image captioning, visual question answering, and zero-shot classification.
6. Test video detection with a short MP4 under 50 MB.
7. Test webcam detection over HTTPS and allow browser camera permission. WebRTC connectivity depends on the browser/network and may not work on every network.

Do not commit a real Hugging Face token to GitHub. Model/provider availability, rate limits, and free-tier credits are controlled by Hugging Face and can change.
