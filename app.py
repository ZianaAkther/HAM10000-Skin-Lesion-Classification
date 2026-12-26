"""HAM10000 skin lesion classifier: Streamlit app for the three trained models.

Run from the repository root:
    streamlit run app.py

Upload a dermatoscopic image, choose a model, and see its prediction. The ResNet18 models also
show a Grad-CAM heatmap. Models are only loaded, never trained. For education only.
"""

import hashlib
import json

import pandas as pd
import streamlit as st

from app_utils import inference

MODELS = {
    "hog_svm": {
        "label": "Model 1 · HOG-SVM",
        "about": "Classic machine learning on HOG shape features of the grey-scale image.",
        "metrics": "results/model1/test/model1_test_metrics.json",
    },
    "resnet18": {
        "label": "Model 2 · ResNet18",
        "about": "Deep learning on the image only, with a Grad-CAM heatmap.",
        "metrics": "results/model2/model2_test_metrics.json",
    },
    "multimodal": {
        "label": "Model 3 · Multimodal ResNet18",
        "about": "Deep learning on the image plus age, sex and body location, with a Grad-CAM heatmap.",
        "metrics": "results/model3/test/model3_test_metrics.json",
    },
}
LOADERS = {"hog_svm": inference.load_hog_svm, "resnet18": inference.load_resnet18,
           "multimodal": inference.load_multimodal}
MALIGNANT_OR_PRECANCEROUS = {"mel", "bcc", "akiec"}
DISCLAIMER = ("This is an academic machine-learning project (CSE 466). Its predictions are **not medical "
              "diagnoses**. For any concern about a skin lesion, please consult a qualified healthcare "
              "professional.")

st.set_page_config(page_title="DermaScope", layout="wide")

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 2.25rem;
    }
    h1, h2, h3 {
        color: #3B2F28;
    }
    [data-testid="stCaptionContainer"] {
        color: #3B2F28;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FBF7F1;
        border-color: #E3D6C3;
    }
    div[data-testid="stRadio"] label:has(input:checked) {
        background-color: #FBF7F1;
        border-radius: 0.5rem;
        box-shadow: inset 3px 0 0 #8A4B2E;
    }
    div.stButton > button[kind="primary"] {
        background-color: #8A4B2E;
        border-color: #8A4B2E;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #8A4B2E;
        border-color: #8A4B2E;
    }
    .dermascope-brand {
        display: flex;
        align-items: center;
        gap: 0.85rem;
        margin-bottom: 1.1rem;
    }
    .dermascope-mark {
        flex: 0 0 auto;
    }
    .dermascope-brand-name {
        color: #3B2F28;
        font-size: 1.8rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.15;
    }
    .dermascope-tagline {
        margin: 0.2rem 0 0.35rem;
        color: #3B2F28;
        font-size: 0.9rem;
    }
    .dermascope-label {
        display: inline-block;
        padding: 0.18rem 0.55rem;
        border: 1px solid #E3D6C3;
        border-radius: 999px;
        background: #FBF7F1;
        color: #3B2F28;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }
    .dermascope-description {
        color: #3B2F28;
        margin-top: -0.5rem;
    }
    .result-label {
        color: #3B2F28;
        font-size: 0.75rem;
        font-weight: 650;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .category-pill {
        display: inline-block;
        padding: 0.3rem 0.55rem;
        border-radius: 0.4rem;
        background: #8A4B2E;
        color: #FBF7F1;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .category-pill--precancerous {
        background: #FBF7F1;
        color: #3B2F28;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- cached loading (once per session)

@st.cache_resource(show_spinner=False)
def get_config():
    return inference.load_project_config()


@st.cache_resource(show_spinner=False)
def get_model(key):
    return LOADERS[key](get_config())


@st.cache_data(show_spinner=False)
def test_scores(path):
    """Macro F1 and balanced accuracy from the committed one-time test evaluation."""
    try:
        with open(inference.REPO_ROOT / path) as f:
            metrics = json.load(f)
        return metrics["macro_f1"], metrics["balanced_accuracy"]
    except (OSError, KeyError, ValueError):
        return None


# ---------------------------------------------------------------- page

config = get_config()
names = config["class_names"]

st.markdown(
    """
    <div class="dermascope-brand">
        <svg class="dermascope-mark" width="38" height="38" viewBox="0 0 40 40"
             role="img" aria-label="Dermatoscope mark">
            <circle cx="17" cy="17" r="10.5" fill="#FBF7F1" stroke="#3B2F28" stroke-width="2.4" />
            <path d="M24.5 24.5 34 34" fill="none" stroke="#8A4B2E" stroke-width="3.2" stroke-linecap="round" />
            <circle cx="17" cy="17" r="3.2" fill="#E3D6C3" />
        </svg>
        <div>
            <div class="dermascope-brand-name">DermaScope</div>
            <p class="dermascope-tagline">AI-assisted skin lesion classification.</p>
            <span class="dermascope-label">Research prototype</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.title("Understand skin lesions through AI.")
st.markdown(
    '<p class="dermascope-description">Explore image-based and multimodal deep learning for seven skin lesion categories.</p>',
    unsafe_allow_html=True,
)

left, right = st.columns([5, 7], gap="large")

with left:
    with st.container(border=True):
        st.subheader("1 · Upload image")
        upload = st.file_uploader("JPEG or PNG, one image", type=["jpg", "jpeg", "png"])
        upload_ok = False
        if upload is not None:
            try:
                inference.check_image(upload.getvalue())
                upload_ok = True
                st.image(upload.getvalue(), caption=upload.name, width="stretch")
            except inference.InvalidImageError as error:
                st.error(f"Cannot use this file: {error}")

        st.subheader("2 · Choose a model")
        model_key = st.radio("Model", list(MODELS), format_func=lambda k: MODELS[k]["label"],
                             label_visibility="collapsed")
        st.caption(MODELS[model_key]["about"])

        metadata_values = None
        if model_key == "multimodal":
            st.subheader("3 · Patient details")
            age_unknown = st.checkbox("Age unknown")
            age = None if age_unknown else st.number_input(
                "Age (years)", min_value=1, max_value=120, value=50, step=1,
                help="The training data had ages up to 85, recorded in steps of 5 years.")
            sex = st.selectbox("Sex", config["sex_categories"], index=config["sex_categories"].index("unknown"))
            location = st.selectbox("Body location", config["localization_categories"],
                                    index=config["localization_categories"].index("unknown"))
            metadata_values = (age, sex, location)

        analyze = st.button("Analyze image", type="primary", disabled=not upload_ok, width="stretch")

# The result belongs to one exact combination of image, model and patient details.
request_key = None
if upload_ok:
    request_key = (hashlib.sha256(upload.getvalue()).hexdigest(), model_key, metadata_values)

if analyze and request_key is not None:
    try:
        with st.spinner("Loading the model and analysing the image..."):
            model = get_model(model_key)
            with inference.uploaded_image_file(upload.getvalue()) as path:
                if model_key == "hog_svm":
                    result = inference.predict_hog_svm(model, path, config)
                elif model_key == "resnet18":
                    result = inference.predict_resnet18(model, path, config)
                else:
                    metadata = inference.encode_patient(*metadata_values, config)
                    result = inference.predict_multimodal(model, path, metadata, config)
        st.session_state["result"] = (request_key, result)
    except inference.ArtifactError as error:
        st.session_state["result"] = (request_key, f"Model file problem: {error}")
    except (inference.InvalidImageError, ValueError) as error:
        st.session_state["result"] = (request_key, f"Cannot analyse this input: {error}")
    except Exception as error:  # keep the page usable if anything unexpected happens
        st.session_state["result"] = (request_key, f"Unexpected error during inference: {error!r}")

stored = st.session_state.get("result")
result = stored[1] if stored and stored[0] == request_key else None

with right:
    if result is None:
        with st.container(border=True):
            st.subheader("Your result will appear here")
            st.markdown("- **The most likely lesion type**, with its name\n"
                        "- **Scores for all seven types** (probabilities, or decision scores for HOG-SVM)\n"
                        "- **Where the model looked**: a Grad-CAM heatmap (ResNet18 models)")
            st.caption("Tip: use a sharp, well-lit dermatoscopic image with the lesion in the centre.")
    elif isinstance(result, str):
        st.error(result)
    else:
        code = result.predicted
        with st.container(border=True):
            st.markdown(f'<div class="result-label">Predicted lesion · {MODELS[model_key]["label"]}</div>',
                        unsafe_allow_html=True)
            details = st.columns([2, 1, 2, 2])
            details[0].markdown("**Lesion name**")
            details[0].header(f"{names[code]} ({code})")
            details[1].markdown("**Class code**")
            details[1].subheader(code)
            details[2].markdown("**Lesion category**")
            if code in MALIGNANT_OR_PRECANCEROUS:
                details[2].markdown('<span class="category-pill category-pill--precancerous">Malignant or pre-cancerous</span>',
                                    unsafe_allow_html=True)
            else:
                details[2].markdown('<span class="category-pill">Benign</span>', unsafe_allow_html=True)
            details[3].markdown("**Confidence**" if result.score_kind == "probability" else "**Score type**")
            if result.score_kind == "probability":
                confidence = result.scores[code]
                details[3].subheader(f"{confidence:.1%}")
            else:
                details[3].markdown("Not a probability")
            for note in result.notes:
                st.caption(note)

        if result.overlay is not None:
            with st.container(border=True):
                st.subheader("Where the model looked")
                image_col, cam_col = st.columns(2)
                image_col.image(result.image, caption="Image as the model saw it (224×224)", width="stretch")
                cam_col.image(result.overlay, caption="Grad-CAM: red = most influence on this prediction",
                              width="stretch")
                st.caption("Grad-CAM highlights image regions that contributed to this prediction. It does not visualize the contribution of patient metadata.")

        with st.container(border=True):
            score_label = "Output probabilities" if result.score_kind == "probability" else "SVM decision scores"
            st.subheader(score_label)
            table = pd.DataFrame({"Code": list(result.scores),
                                  "Lesion type": [names[c] for c in result.scores],
                                  "Score": list(result.scores.values())})
            table = table.sort_values("Score", ascending=False)
            table["Class"] = table.apply(
                lambda row: f"{row['Lesion type']} ({row['Code']})" + (" · predicted" if row["Code"] == code else ""),
                axis=1,
            )
            st.caption("The predicted class is marked in the chart.")
            st.bar_chart(table.set_index("Class")[["Score"]], horizontal=True, height=300)
            if result.score_kind == "probability":
                column = st.column_config.ProgressColumn("Probability", format="percent",
                                                         min_value=0.0, max_value=1.0)
            else:
                column = st.column_config.NumberColumn("Decision score (not a probability)", format="%.3f")
            st.dataframe(table, hide_index=True, width="stretch", column_config={"Score": column})

        scores = test_scores(MODELS[model_key]["metrics"])
        with st.container(border=True):
            st.subheader("Model performance")
            if scores is None:
                st.caption("Held-out test metrics are unavailable for this model.")
            else:
                metric_cols = st.columns(2)
                metric_cols[0].metric("Macro F1", f"{scores[0]:.3f}")
                metric_cols[1].metric("Balanced accuracy", f"{scores[1]:.3f}")
                st.caption("These metrics are calculated on the held-out test dataset. They describe the model's overall performance across test samples, not the prediction for the uploaded image.")

st.divider()
st.caption("HAM10000  CSE 466  Educational use only")
st.info(DISCLAIMER)
