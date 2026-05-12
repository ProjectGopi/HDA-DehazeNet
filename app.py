import streamlit as st
import numpy as np
import cv2
import yaml
from streamlit_image_comparison import image_comparison

from models.synthetic.advanced_generator import (
    generate_random_depth,
    generate_spatial_beta,
    generate_spatial_atmosphere,
    add_illumination_variation,
    add_sensor_noise
)

from models.classical.dark_channel import get_dark_channel
from models.classical.atmospheric_light import estimate_atmospheric_light
from models.classical.transmission import estimate_transmission
from models.classical.guided_filter import guided_filter
from models.classical.radiance import recover_radiance

from models.cnn_refiner.inference import CNNRefiner
from models.detection.detect import YOLODetector
from evaluation.metrics import compute_metrics


st.set_page_config(page_title="Hybrid Dehazing System", layout="wide")

st.title("Hybrid Physics-Informed Image Dehazing Framework")

# Load config
try:
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
except Exception:
    config = {}

st.sidebar.header("Configuration")

haze_strength = st.sidebar.slider("Haze Intensity", 0.8, 2.2, 1.6)
show_trans = st.sidebar.checkbox("Show Transmission Maps", True)
show_architecture = st.sidebar.checkbox("Show Architecture Diagram", False)
enable_quality_eval = st.sidebar.checkbox("Enable Full Evaluation (PSNR/SSIM/MSE)", False)

def normalize_display(img):
    img = np.clip(img, 0, 1)
    return (img - img.min()) / (img.max() - img.min() + 1e-8)

def color_map(img):
    img = normalize_display(img)
    img = (img * 255).astype(np.uint8)
    return cv2.applyColorMap(img, cv2.COLORMAP_JET)

def load_image(uploaded_file):
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, 1)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return image_rgb.astype(np.float32) / 255.0


@st.cache_resource
def load_refiner_resource(
    model_path,
    n_residual_encoder,
    n_residual_bottleneck,
    n_residual_decoder,
    output_mode,
    use_attention,
    omega,
    patch_size,
    guided_radius,
    guided_eps
):
    return CNNRefiner(
        model_path,
        n_residual_encoder=n_residual_encoder,
        n_residual_bottleneck=n_residual_bottleneck,
        n_residual_decoder=n_residual_decoder,
        output_mode=output_mode,
        use_attention=use_attention,
        dehaze_params={
            'omega': omega,
            'patch_size': patch_size,
            'guided_radius': guided_radius,
            'guided_eps': guided_eps
        }
    )


@st.cache_resource
def load_detector_resource(model_path):
    return YOLODetector(model_path)


uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png"])

if enable_quality_eval:
    gt_file = st.file_uploader("Upload Ground Truth Image", type=["jpg", "png"])
else:
    gt_file = None

if uploaded_file:

    with st.spinner("Processing Image..."):

        clean = load_image(uploaded_file)
        h, w = clean.shape[:2]

        # Generate haze
        clean_mod = add_illumination_variation(clean)
        depth = generate_random_depth(h, w)
        beta_map = generate_spatial_beta(h, w) * haze_strength
        transmission = np.exp(-beta_map * depth)
        A_map = generate_spatial_atmosphere(h, w)

        hazy = clean_mod * transmission[:, :, None] + A_map * (1 - transmission[:, :, None])
        hazy = add_sensor_noise(hazy)
        hazy = np.clip(hazy, 0, 1)

        # Classical
        dark = get_dark_channel(hazy)
        A = estimate_atmospheric_light(hazy, dark)
        raw_trans = estimate_transmission(hazy, A)

        gray = cv2.cvtColor((hazy * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        gray = gray.astype(np.float32) / 255.0
        classical_trans = guided_filter(gray, raw_trans)
        classical_output = recover_radiance(hazy, classical_trans, A)

        # Hybrid
        try:
            cfg_cnn = config.get('cnn', {})
            cfg_dehaze = config.get('dehaze', {})
            refiner = load_refiner_resource(
                "models/cnn_refiner/checkpoints/best_model.pth",
                cfg_cnn.get('n_residual_encoder', 2),
                cfg_cnn.get('n_residual_bottleneck', 4),
                cfg_cnn.get('n_residual_decoder', 2),
                cfg_cnn.get('output_mode', 'residual'),
                cfg_cnn.get('use_attention', False),
                cfg_dehaze.get('omega', 0.95),
                cfg_dehaze.get('patch_size', 15),
                cfg_dehaze.get('guided_radius', 40),
                cfg_dehaze.get('guided_eps', 1e-3)
            )
            refined_trans, A_refined = refiner.refine(hazy)
            hybrid_output = recover_radiance(hazy, refined_trans, A_refined)
        except Exception as e:
            st.error(f"Failed to load Hybrid CNN: {e}. Falling back to Classical DCP.")
            hybrid_output = classical_output
            refined_trans = classical_trans

        # Detection
        detector = load_detector_resource(config.get('detection', {}).get('model', 'yolov8n.pt'))
        hazy_conf = detector.detect((hazy * 255).astype(np.uint8))[1]
        classical_conf = detector.detect((classical_output * 255).astype(np.uint8))[1]
        hybrid_conf = detector.detect((hybrid_output * 255).astype(np.uint8))[1]

        # No-reference metrics: NIQE when available, otherwise BRISQUE.
        m_hazy = compute_metrics(hazy, hazy, include_brisque=True, include_lpips=False, include_niqe=True)
        m_cls  = compute_metrics(hazy, classical_output, include_brisque=True, include_lpips=False, include_niqe=True)
        m_hyb  = compute_metrics(hazy, hybrid_output, include_brisque=True, include_lpips=False, include_niqe=True)

    st.subheader("Interactive Comparison: Hazy vs Hybrid")

    image_comparison(
        img1=(hazy * 255).astype(np.uint8),
        img2=(hybrid_output * 255).astype(np.uint8),
        label1="Hazy",
        label2="Hybrid"
    )

    if show_trans:
        st.subheader("Transmission Maps")
        col1, col2 = st.columns(2)
        col1.image(color_map(classical_trans), caption="Classical DCP", width="stretch")
        col2.image(color_map(refined_trans), caption="Hybrid Refined", width="stretch")

    st.subheader("Evaluation Results")

    col_det, col_niqe = st.columns(2)

    with col_det:
        st.markdown("**YOLOv8 Average Detection Confidence**")
        improvement = hybrid_conf - classical_conf
        st.markdown(f"""
        - Hazy: **{hazy_conf:.4f}**
        - Classical: **{classical_conf:.4f}**
        - Hybrid: **{hybrid_conf:.4f}**
        - **Gain (Hybrid over Classical): {improvement:+.4f}**
        """)

    with col_niqe:
        no_ref_key = 'niqe' if 'niqe' in m_hazy else 'brisque'
        if no_ref_key in m_hazy:
            no_ref_name = 'NIQE' if no_ref_key == 'niqe' else 'BRISQUE'
            st.markdown(f"**{no_ref_name} (No-Reference Image Quality - *Lower is Better*)**")
            st.markdown(f"""
            - Hazy: **{m_hazy.get(no_ref_key, 0):.4f}**
            - Classical: **{m_cls.get(no_ref_key, 0):.4f}**
            - Hybrid: **{m_hyb.get(no_ref_key, 0):.4f}**
            """)
        else:
            st.info("No-reference quality metric unavailable for this image.")

    if gt_file:
        gt = load_image(gt_file)
        if gt.shape != hybrid_output.shape:
             gt = cv2.resize(gt, (hybrid_output.shape[1], hybrid_output.shape[0]))

        m_gt_cls = compute_metrics(gt, classical_output, include_niqe=False)
        m_gt_hyb = compute_metrics(gt, hybrid_output, include_niqe=False)

        st.subheader("Full-Reference Quality Metrics (vs Ground Truth)")
        
        st.markdown("""
        | Metric | Classical DCP | Hybrid CNN |
        |---|---|---|
        | **PSNR ↑** | {:.2f} dB | **{:.2f} dB** |
        | **SSIM ↑** | {:.4f} | **{:.4f}** |
        | **MSE ↓**  | {:.6f} | **{:.6f}** |
        """.format(
            m_gt_cls['psnr'], m_gt_hyb['psnr'],
            m_gt_cls['ssim'], m_gt_hyb['ssim'],
            m_gt_cls['mse'],  m_gt_hyb['mse']
        ))

    st.download_button(
        "Download Hybrid Output",
        data=cv2.imencode('.png', cv2.cvtColor((hybrid_output * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))[1].tobytes(),
        file_name="hybrid_output.png"
    )

if show_architecture:
    st.subheader("System Architecture")
    try:
        st.image("assets/architecture.png", width="stretch")
    except:
        st.info("Architecture image not found. See README.md for details.")
