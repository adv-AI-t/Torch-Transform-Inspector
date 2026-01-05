"""
Streamlit UI module for interactive torchvision transform visualization.

This module provides an optional Streamlit-based UI that allows users to
interactively adjust transform hyperparameters and see results in real-time.
"""

from typing import Dict, Any
from PIL import Image
import streamlit as st
from torchvision import transforms

from .utils import load_image, to_displayable, unwrap_transforms


# Transform registry: maps transform names to their parameter builders
TRANSFORM_REGISTRY: Dict[str, callable] = {}


def register_transform(name: str, builder_func: callable):
    """
    Register a transform builder function for the UI.
    
    Args:
        name: Display name of the transform
        builder_func: Function that takes a dict of parameters and returns a transform instance
    """
    TRANSFORM_REGISTRY[name] = builder_func


def build_resize_transform(params: Dict[str, Any]) -> transforms.Resize:
    """Build Resize transform from UI parameters."""
    size = params.get("size", 256)
    interpolation = params.get("interpolation", "bilinear")
    interpolation_map = {
        "bilinear": transforms.InterpolationMode.BILINEAR,
        "nearest": transforms.InterpolationMode.NEAREST,
        "bicubic": transforms.InterpolationMode.BICUBIC,
    }
    return transforms.Resize(size, interpolation=interpolation_map.get(interpolation, transforms.InterpolationMode.BILINEAR))


def build_random_resized_crop_transform(params: Dict[str, Any]) -> transforms.RandomResizedCrop:
    """Build RandomResizedCrop transform from UI parameters."""
    size = params.get("size", 224)
    scale_min = params.get("scale_min", 0.08)
    scale_max = params.get("scale_max", 1.0)
    ratio_min = params.get("ratio_min", 0.75)
    ratio_max = params.get("ratio_max", 1.33)
    interpolation = params.get("interpolation", "bilinear")
    interpolation_map = {
        "bilinear": transforms.InterpolationMode.BILINEAR,
        "nearest": transforms.InterpolationMode.NEAREST,
        "bicubic": transforms.InterpolationMode.BICUBIC,
    }
    return transforms.RandomResizedCrop(
        size,
        scale=(scale_min, scale_max),
        ratio=(ratio_min, ratio_max),
        interpolation=interpolation_map.get(interpolation, transforms.InterpolationMode.BILINEAR)
    )


def build_center_crop_transform(params: Dict[str, Any]) -> transforms.CenterCrop:
    """Build CenterCrop transform from UI parameters."""
    size = params.get("size", 224)
    return transforms.CenterCrop(size)


def build_random_horizontal_flip_transform(params: Dict[str, Any]) -> transforms.RandomHorizontalFlip:
    """Build RandomHorizontalFlip transform from UI parameters."""
    p = params.get("p", 0.5)
    return transforms.RandomHorizontalFlip(p=p)


def build_random_vertical_flip_transform(params: Dict[str, Any]) -> transforms.RandomVerticalFlip:
    """Build RandomVerticalFlip transform from UI parameters."""
    p = params.get("p", 0.5)
    return transforms.RandomVerticalFlip(p=p)


def build_color_jitter_transform(params: Dict[str, Any]) -> transforms.ColorJitter:
    """Build ColorJitter transform from UI parameters."""
    brightness = params.get("brightness", 0.0)
    contrast = params.get("contrast", 0.0)
    saturation = params.get("saturation", 0.0)
    hue = params.get("hue", 0.0)
    return transforms.ColorJitter(
        brightness=brightness,
        contrast=contrast,
        saturation=saturation,
        hue=hue
    )


def build_random_rotation_transform(params: Dict[str, Any]) -> transforms.RandomRotation:
    """Build RandomRotation transform from UI parameters."""
    degrees = params.get("degrees", 0)
    interpolation = params.get("interpolation", "nearest")
    fill = params.get("fill", 0)
    interpolation_map = {
        "nearest": transforms.InterpolationMode.NEAREST,
        "bilinear": transforms.InterpolationMode.BILINEAR,
        "bicubic": transforms.InterpolationMode.BICUBIC,
    }
    return transforms.RandomRotation(
        degrees=degrees,
        interpolation=interpolation_map.get(interpolation, transforms.InterpolationMode.NEAREST),
        fill=fill
    )


def build_random_affine_transform(params: Dict[str, Any]) -> transforms.RandomAffine:
    """Build RandomAffine transform from UI parameters."""
    degrees = params.get("degrees", 0)
    translate_x = params.get("translate_x", 0.0)
    translate_y = params.get("translate_y", 0.0)
    scale_min = params.get("scale_min", 1.0)
    scale_max = params.get("scale_max", 1.0)
    shear = params.get("shear", 0)
    interpolation = params.get("interpolation", "nearest")
    fill = params.get("fill", 0)
    interpolation_map = {
        "nearest": transforms.InterpolationMode.NEAREST,
        "bilinear": transforms.InterpolationMode.BILINEAR,
        "bicubic": transforms.InterpolationMode.BICUBIC,
    }
    return transforms.RandomAffine(
        degrees=degrees,
        translate=(translate_x, translate_y),
        scale=(scale_min, scale_max),
        shear=shear,
        interpolation=interpolation_map.get(interpolation, transforms.InterpolationMode.NEAREST),
        fill=fill
    )


def build_grayscale_transform(params: Dict[str, Any]) -> transforms.Grayscale:
    """Build Grayscale transform from UI parameters."""
    num_output_channels = params.get("num_output_channels", 1)
    return transforms.Grayscale(num_output_channels=num_output_channels)


def build_gaussian_blur_transform(params: Dict[str, Any]) -> transforms.GaussianBlur:
    """Build GaussianBlur transform from UI parameters."""
    kernel_size = params.get("kernel_size", 3)
    sigma_min = params.get("sigma_min", 0.1)
    sigma_max = params.get("sigma_max", 2.0)
    return transforms.GaussianBlur(
        kernel_size=kernel_size,
        sigma=(sigma_min, sigma_max)
    )


def build_random_perspective_transform(params: Dict[str, Any]) -> transforms.RandomPerspective:
    """Build RandomPerspective transform from UI parameters."""
    distortion_scale = params.get("distortion_scale", 0.5)
    p = params.get("p", 0.5)
    interpolation = params.get("interpolation", "bilinear")
    fill = params.get("fill", 0)
    interpolation_map = {
        "bilinear": transforms.InterpolationMode.BILINEAR,
        "nearest": transforms.InterpolationMode.NEAREST,
        "bicubic": transforms.InterpolationMode.BICUBIC,
    }
    return transforms.RandomPerspective(
        distortion_scale=distortion_scale,
        p=p,
        interpolation=interpolation_map.get(interpolation, transforms.InterpolationMode.BILINEAR),
        fill=fill
    )


def build_to_tensor_transform(params: Dict[str, Any]) -> transforms.ToTensor:
    """Build ToTensor transform from UI parameters."""
    return transforms.ToTensor()


def build_normalize_transform(params: Dict[str, Any]) -> transforms.Normalize:
    """Build Normalize transform from UI parameters."""
    mean_r = params.get("mean_r", 0.5)
    mean_g = params.get("mean_g", 0.5)
    mean_b = params.get("mean_b", 0.5)
    std_r = params.get("std_r", 0.5)
    std_g = params.get("std_g", 0.5)
    std_b = params.get("std_b", 0.5)
    return transforms.Normalize(
        mean=[mean_r, mean_g, mean_b],
        std=[std_r, std_g, std_b]
    )


# Register all built-in transforms
register_transform("Resize", build_resize_transform)
register_transform("RandomResizedCrop", build_random_resized_crop_transform)
register_transform("CenterCrop", build_center_crop_transform)
register_transform("RandomHorizontalFlip", build_random_horizontal_flip_transform)
register_transform("RandomVerticalFlip", build_random_vertical_flip_transform)
register_transform("ColorJitter", build_color_jitter_transform)
register_transform("RandomRotation", build_random_rotation_transform)
register_transform("RandomAffine", build_random_affine_transform)
register_transform("Grayscale", build_grayscale_transform)
register_transform("GaussianBlur", build_gaussian_blur_transform)
register_transform("RandomPerspective", build_random_perspective_transform)
register_transform("ToTensor", build_to_tensor_transform)
register_transform("Normalize", build_normalize_transform)


def render_transform_controls(transform_name: str, key_prefix: str) -> Dict[str, Any]:
    """
    Render Streamlit UI controls for a transform and return its parameters.
    
    Args:
        transform_name: Name of the transform
        key_prefix: Unique prefix for Streamlit widget keys
        
    Returns:
        Dictionary of parameter values
    """
    params = {}
    
    with st.expander(f"⚙️ {transform_name}", expanded=False):
        if transform_name == "Resize":
            params["size"] = st.number_input("Size", min_value=1, value=256, key=f"{key_prefix}_size")
            params["interpolation"] = st.selectbox(
                "Interpolation",
                ["bilinear", "nearest", "bicubic"],
                index=0,
                key=f"{key_prefix}_interpolation"
            )
            
        elif transform_name == "RandomResizedCrop":
            params["size"] = st.number_input("Size", min_value=1, value=224, key=f"{key_prefix}_size")
            col1, col2 = st.columns(2)
            with col1:
                params["scale_min"] = st.slider("Scale Min", 0.0, 1.0, 0.08, key=f"{key_prefix}_scale_min")
            with col2:
                params["scale_max"] = st.slider("Scale Max", 0.0, 1.0, 1.0, key=f"{key_prefix}_scale_max")
            col1, col2 = st.columns(2)
            with col1:
                params["ratio_min"] = st.slider("Ratio Min", 0.1, 2.0, 0.75, key=f"{key_prefix}_ratio_min")
            with col2:
                params["ratio_max"] = st.slider("Ratio Max", 0.1, 2.0, 1.33, key=f"{key_prefix}_ratio_max")
            params["interpolation"] = st.selectbox(
                "Interpolation",
                ["bilinear", "nearest", "bicubic"],
                index=0,
                key=f"{key_prefix}_interpolation"
            )
            
        elif transform_name == "CenterCrop":
            params["size"] = st.number_input("Size", min_value=1, value=224, key=f"{key_prefix}_size")
            
        elif transform_name == "RandomHorizontalFlip":
            params["p"] = st.slider("Probability", 0.0, 1.0, 0.5, key=f"{key_prefix}_p")
            
        elif transform_name == "RandomVerticalFlip":
            params["p"] = st.slider("Probability", 0.0, 1.0, 0.5, key=f"{key_prefix}_p")
            
        elif transform_name == "ColorJitter":
            params["brightness"] = st.slider("Brightness", 0.0, 1.0, 0.0, key=f"{key_prefix}_brightness")
            params["contrast"] = st.slider("Contrast", 0.0, 1.0, 0.0, key=f"{key_prefix}_contrast")
            params["saturation"] = st.slider("Saturation", 0.0, 1.0, 0.0, key=f"{key_prefix}_saturation")
            params["hue"] = st.slider("Hue", 0.0, 0.5, 0.0, key=f"{key_prefix}_hue")
            
        elif transform_name == "RandomRotation":
            params["degrees"] = st.slider("Degrees", 0, 180, 0, key=f"{key_prefix}_degrees")
            params["interpolation"] = st.selectbox(
                "Interpolation",
                ["nearest", "bilinear", "bicubic"],
                index=0,
                key=f"{key_prefix}_interpolation"
            )
            params["fill"] = st.number_input("Fill Value", value=0, key=f"{key_prefix}_fill")
            
        elif transform_name == "RandomAffine":
            params["degrees"] = st.slider("Degrees", 0, 180, 0, key=f"{key_prefix}_degrees")
            col1, col2 = st.columns(2)
            with col1:
                params["translate_x"] = st.slider("Translate X", 0.0, 1.0, 0.0, key=f"{key_prefix}_translate_x")
            with col2:
                params["translate_y"] = st.slider("Translate Y", 0.0, 1.0, 0.0, key=f"{key_prefix}_translate_y")
            col1, col2 = st.columns(2)
            with col1:
                params["scale_min"] = st.slider("Scale Min", 0.1, 2.0, 1.0, key=f"{key_prefix}_scale_min")
            with col2:
                params["scale_max"] = st.slider("Scale Max", 0.1, 2.0, 1.0, key=f"{key_prefix}_scale_max")
            params["shear"] = st.slider("Shear", 0, 45, 0, key=f"{key_prefix}_shear")
            params["interpolation"] = st.selectbox(
                "Interpolation",
                ["nearest", "bilinear", "bicubic"],
                index=0,
                key=f"{key_prefix}_interpolation"
            )
            params["fill"] = st.number_input("Fill Value", value=0, key=f"{key_prefix}_fill")
            
        elif transform_name == "Grayscale":
            params["num_output_channels"] = st.selectbox(
                "Output Channels",
                [1, 3],
                index=0,
                key=f"{key_prefix}_num_output_channels"
            )
            
        elif transform_name == "GaussianBlur":
            params["kernel_size"] = st.selectbox(
                "Kernel Size",
                [3, 5, 7, 9],
                index=0,
                key=f"{key_prefix}_kernel_size"
            )
            col1, col2 = st.columns(2)
            with col1:
                params["sigma_min"] = st.slider("Sigma Min", 0.1, 5.0, 0.1, key=f"{key_prefix}_sigma_min")
            with col2:
                params["sigma_max"] = st.slider("Sigma Max", 0.1, 5.0, 2.0, key=f"{key_prefix}_sigma_max")
            
        elif transform_name == "RandomPerspective":
            params["distortion_scale"] = st.slider("Distortion Scale", 0.0, 1.0, 0.5, key=f"{key_prefix}_distortion_scale")
            params["p"] = st.slider("Probability", 0.0, 1.0, 0.5, key=f"{key_prefix}_p")
            params["interpolation"] = st.selectbox(
                "Interpolation",
                ["bilinear", "nearest", "bicubic"],
                index=0,
                key=f"{key_prefix}_interpolation"
            )
            params["fill"] = st.number_input("Fill Value", value=0, key=f"{key_prefix}_fill")
            
        elif transform_name == "ToTensor":
            st.info("Converts PIL Image to Tensor. No parameters needed.")
            
        elif transform_name == "Normalize":
            st.write("**Mean values:**")
            col1, col2, col3 = st.columns(3)
            with col1:
                params["mean_r"] = st.number_input("R", value=0.5, key=f"{key_prefix}_mean_r")
            with col2:
                params["mean_g"] = st.number_input("G", value=0.5, key=f"{key_prefix}_mean_g")
            with col3:
                params["mean_b"] = st.number_input("B", value=0.5, key=f"{key_prefix}_mean_b")
            st.write("**Std values:**")
            col1, col2, col3 = st.columns(3)
            with col1:
                params["std_r"] = st.number_input("R", value=0.5, key=f"{key_prefix}_std_r")
            with col2:
                params["std_g"] = st.number_input("G", value=0.5, key=f"{key_prefix}_std_g")
            with col3:
                params["std_b"] = st.number_input("B", value=0.5, key=f"{key_prefix}_std_b")
    
    return params


def build_transform_from_params(transform_name: str, params: Dict[str, Any]):
    """
    Build a transform instance from its name and parameters.
    
    Args:
        transform_name: Name of the transform
        params: Dictionary of parameters
        
    Returns:
        Transform instance
    """
    if transform_name not in TRANSFORM_REGISTRY:
        raise ValueError(f"Unknown transform: {transform_name}")
    
    builder = TRANSFORM_REGISTRY[transform_name]
    return builder(params)


def render_streamlit_ui():
    """
    Main Streamlit UI rendering function.
    This is the entry point for the interactive UI.
    """
    st.set_page_config(
        page_title="Torch Transform Inspector",
        page_icon="🖼️",
        layout="wide"
    )
    
    st.title("🖼️ Torch Transform Inspector")
    st.markdown("**Interactive visualization of torchvision transforms**")
    
    # Sidebar for transform configuration
    with st.sidebar:
        st.header("📋 Transform Pipeline")
        
        # Available transforms
        available_transforms = list(TRANSFORM_REGISTRY.keys())
        
        # Transform selection
        selected_transforms = st.multiselect(
            "Select transforms (in order):",
            available_transforms,
            default=["Resize", "RandomResizedCrop", "RandomHorizontalFlip", "ColorJitter"],
            key="transform_selection"
        )
        
        # Render controls for each selected transform
        transform_params = {}
        for i, transform_name in enumerate(selected_transforms):
            params = render_transform_controls(transform_name, f"transform_{i}_{transform_name}")
            transform_params[transform_name] = params
        
        st.divider()
        
        # Visualization options
        st.header("🎨 Visualization Options")
        mode = st.radio(
            "Visualization Mode:",
            ["Step-by-step", "Random Samples"],
            index=0,
            key="viz_mode"
        )
        
        if mode == "Random Samples":
            n_samples = st.slider("Number of samples", 1, 20, 6, key="n_samples")
        else:
            n_samples = None
        
        cols = st.slider("Grid columns", 1, 6, 3, key="cols")
    
    # Main content area
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.header("📤 Image Input")
        image_source = st.radio(
            "Image source:",
            ["Upload", "URL"],
            key="image_source"
        )
        
        image = None
        if image_source == "Upload":
            uploaded_file = st.file_uploader(
                "Choose an image...",
                type=["jpg", "jpeg", "png", "bmp"],
                key="uploaded_image"
            )
            if uploaded_file is not None:
                image = Image.open(uploaded_file).convert("RGB")
                st.image(image, caption="Input Image")
        else:
            image_url = st.text_input("Image URL", key="image_url")
            if image_url:
                try:
                    try:
                        import requests
                    except ImportError:
                        st.error("The 'requests' library is required for URL image loading. Install it with: pip install requests")
                        image = None
                    else:
                        from io import BytesIO
                        response = requests.get(image_url, timeout=10)
                        response.raise_for_status()
                        image = Image.open(BytesIO(response.content)).convert("RGB")
                        st.image(image, caption="Input Image")
                except Exception as e:
                    st.error(f"Failed to load image from URL: {e}")
                    image = None
    
    with col2:
        st.header("🎯 Output")
        
        if image is None:
            st.info("👈 Please upload an image or provide a URL to get started.")
        elif not selected_transforms:
            st.info("👈 Please select at least one transform from the sidebar.")
        else:
            try:
                # Build transform pipeline
                transform_list = []
                for transform_name in selected_transforms:
                    params = transform_params.get(transform_name, {})
                    transform = build_transform_from_params(transform_name, params)
                    transform_list.append(transform)
                
                if not transform_list:
                    st.warning("No transforms selected.")
                    return
                
                pipeline = transforms.Compose(transform_list)
                
                # Apply visualization
                if mode == "Step-by-step":
                    # Use existing inspect_transforms logic but adapt for Streamlit
                    img = load_image(image)
                    transforms_list = unwrap_transforms(pipeline)
                    
                    images = [to_displayable(img)]
                    current = img
                    
                    for t in transforms_list:
                        current = t(current)
                        images.append(to_displayable(current))
                    
                    # Display in Streamlit grid
                    transform_names = [t.__class__.__name__ for t in transforms_list]
                    titles = ["Original"] + transform_names
                    
                    # Create grid layout
                    num_images = len(images)
                    num_cols = min(cols, num_images)
                    num_rows = (num_images + num_cols - 1) // num_cols
                    
                    for row in range(num_rows):
                        cols_list = st.columns(num_cols)
                        for col_idx in range(num_cols):
                            img_idx = row * num_cols + col_idx
                            if img_idx < num_images:
                                with cols_list[col_idx]:
                                    st.image(images[img_idx], caption=titles[img_idx])
                
                else:  # Random Samples
                    # Use existing inspect_random logic but adapt for Streamlit
                    img = load_image(image)
                    
                    images = []
                    titles = []
                    
                    for i in range(n_samples):
                        out = pipeline(img)
                        images.append(to_displayable(out))
                        titles.append(f"Sample {i+1}")
                    
                    # Display in Streamlit grid
                    num_cols = min(cols, len(images))
                    num_rows = (len(images) + num_cols - 1) // num_cols
                    
                    for row in range(num_rows):
                        cols_list = st.columns(num_cols)
                        for col_idx in range(num_cols):
                            img_idx = row * num_cols + col_idx
                            if img_idx < len(images):
                                with cols_list[col_idx]:
                                    st.image(images[img_idx], caption=titles[img_idx])
            
            except Exception as e:
                st.error(f"Error applying transforms: {e}")
                st.exception(e)
    
    # Footer
    st.divider()
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            <a href='https://github.com/kanaad-lims/torch-transform-inspector'>GitHub</a></p>
        </div>
        """,
        unsafe_allow_html=True
    )

