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

st.set_page_config(page_title="HAM10000 skin lesion classifier", layout="wide")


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

st.title("Check a skin lesion image")
st.caption("HAM10000 · CSE 466 · For education only")
st.write("Upload a dermatoscopic image, choose one of our three trained models, and see which of the "
         "seven lesion types it predicts and why.")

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
            st.caption(f"MOST LIKELY · {MODELS[model_key]['label']}")
            st.header(f"{names[code]} ({code})")
            if code in MALIGNANT_OR_PRECANCEROUS:
                st.markdown(":red-background[Malignant or pre-cancerous lesion type]")
            else:
                st.markdown(":green-background[Benign lesion type]")
            if result.score_kind == "probability":
                confidence = result.scores[code]
                st.progress(confidence, text=f"Model confidence: {confidence:.1%}")
            for note in result.notes:
                st.caption(note)

        if result.overlay is not None:
            with st.container(border=True):
                st.subheader("Where the model looked")
                image_col, cam_col = st.columns(2)
                image_col.image(result.image, caption="Image as the model saw it (224×224)", width="stretch")
                cam_col.image(result.overlay, caption="Grad-CAM: red = most influence on this prediction",
                              width="stretch")
                if model_key == "multimodal":
                    st.caption("Grad-CAM explains the image part of the decision only, not the effect of "
                               "age, sex or body location.")

        with st.container(border=True):
            st.subheader("All seven lesion types")
            table = pd.DataFrame({"Code": list(result.scores),
                                  "Lesion type": [names[c] for c in result.scores],
                                  "Score": list(result.scores.values())})
            table = table.sort_values("Score", ascending=False)
            if result.score_kind == "probability":
                column = st.column_config.ProgressColumn("Probability", format="percent",
                                                         min_value=0.0, max_value=1.0)
            else:
                column = st.column_config.NumberColumn("Decision score (not a probability)", format="%.3f")
            st.dataframe(table, hide_index=True, width="stretch", column_config={"Score": column})

        scores = test_scores(MODELS[model_key]["metrics"])
        if scores:
            st.caption(f"This model on the held-out test set: macro F1 {scores[0]:.3f}, "
                       f"balanced accuracy {scores[1]:.3f}.")

st.divider()
st.info(DISCLAIMER)
