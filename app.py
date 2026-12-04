from PIL import Image, ImageOps
import base64
from pathlib import Path
import streamlit as st
from io import BytesIO
import requests 
import pandas as pd
import plotly.express as px
import io





API_URL = "https://agriguard-ai-bli0.onrender.com/predict"

# Define request

def predict_image_api(image):
    image_buffer = io.BytesIO()

    # Convert image to RGB before saving as JPEG
    image = image.convert("RGB")

    image.save(image_buffer, format="JPEG")
    image_buffer.seek(0)

    files = {
        "file": ("image.jpg", image_buffer, "image/jpeg")
    }

    response = requests.post(
        f"{API_URL}/predict",
        files=files
    )

    if response.status_code == 200:
        result = response.json()
        return result["predicted_class"], result["confidence"]

    else:
        st.error(f"API Error: {response.status_code}")
        st.code(response.text)
        st.stop()



# Page configuration
st.set_page_config(
    page_title="AgriGuard AI",
    page_icon="",
    layout="wide"
)

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #143D2B;
}

h1, h2, h3 {
    color: #FFFFFF;
}

p, label {
    color: #E0EAE3;
}

.metric-card {
    background-color: #20543B;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #397451;
    text-align: center;
}

.metric-card h2 {
    color: #FFFFFF;
    font-size: 25px;
    margin: 0;
}

.metric-card p {
    color: #C5D8CB;
    font-size: 13px;
    margin: 4px 0 0 0;
}

div.stButton > button {
    background-color: #143D2B;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 0.6rem 1.5rem;
}
</style>
""", unsafe_allow_html=True)


# Support crop format 

def crop_card(image_path, crop_name, emoji):

    image_data = base64.b64encode(
        Path(image_path).read_bytes()
    ).decode()

    st.markdown(f"""
        <div style="
            height: 220px;
            width: 100%;
            border-radius: 14px;
            overflow: hidden;
            position: relative;
            background-image:
                linear-gradient(
                    to top,
                    rgba(0,0,0,0.8),
                    transparent 55%
                ),
                url('data:image/png;base64,{image_data}');
            background-size: cover;
            background-position: center;
            display: flex;
            align-items: flex-end;
            border: 1px solid #397451;
            margin-bottom: 10px;
        ">
            <div style="
                width: 100%;
                padding: 15px;
                color: white;
                font-size: 18px;
                font-weight: bold;
            ">
                {emoji} {crop_name}
            </div>
        </div>
    """, unsafe_allow_html=True)


# Sidebar navigation
st.sidebar.title("🌱 AgriGuard AI")
st.sidebar.caption("Intelligent Plant Health Detection")

st.sidebar.divider()

section = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Disease Prediction",
        "Project Insights"
    ],
    label_visibility="collapsed"
)

st.sidebar.divider()

st.sidebar.caption(
    "CNN-Based Plant Disease & Pest Classification"
)


# SECTION 1: OVERVIEW
if section == "Overview":

    st.title("🌱 AgriGuard AI")
    st.subheader("Intelligent Plant Health Detection")

    st.write(
        "An AI-powered plant health classification system "
        "designed to identify diseases and pest-related conditions "
        "from plant leaf images."
    )

    # Header metrics
    col1, col2, col3 = st.columns(3)

    metrics = [
        ("30", "Disease & Pest Classes"),
        ("3", "Supported Crops"),
        ("AI", "Deep Learning Powered")
    ]

    for col, (value, label) in zip(
        [col1, col2, col3], metrics
    ):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <h2>{value}</h2>
                <p>{label}</p>
            </div>
            """, unsafe_allow_html=True)

    st.divider()

   


    # Supported Crops
    st.markdown("### 🌱 Supported Crops")

    st.caption(
        "AgriGuard AI supports disease and pest classification "
        "across three major agricultural crops.")

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        crop_card("images/maize.png", "Maize", "")

    with col2:
        crop_card("images/tomato.png", "Tomato", "")

    with col3:
        crop_card("images/onion.png", "Onion", "")


    st.divider()

    st.markdown("### How AgriGuard AI Works")

    st.write(
        "1. Upload a plant leaf image."
    )
    st.write(
        "2. The CNN model processes the image."
    )
    st.write(
        "3. The model predicts one of the 30 classes."
    )
    st.write(
        "4. The predicted condition is displayed."
    )


# SECTION 2: DISEASE PREDICTION

elif section == "Disease Prediction":

    st.title("🔍 Disease Prediction")

    st.write(
        "Upload a plant leaf image or use your camera "
        "to identify possible diseases and pest conditions.")

    # Choose image source
    input_method = st.radio(
        "Choose Image Source", ["Upload Image", "Use Camera"],
        horizontal=True)

    image_file = None

    # Upload an existing image
    if input_method == "Upload Image":

        image_file = st.file_uploader( "Upload a plant leaf image",
            type=["jpg", "jpeg", "png"])

    # Capture image using camera
    else:

        image_file = st.camera_input(
            "Take a picture of a plant leaf")

    # Process selected image
    if image_file is not None:

        image = Image.open(image_file)

        st.markdown("### Image Preview")

        st.image(
            image,
            caption="Selected Plant Image",
            use_container_width=True
        )

        if st.button("🔍 Analyze Plant Image"):

            with st.spinner("Analyzing plant image..."):

                predicted_class, confidence = predict_image_api(image)

            st.success("Analysis Complete!")

            st.markdown("### Prediction Result")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Condition", predicted_class)

            with col2:
                st.metric(
                    "Confidence Score",
                    f"{confidence:.2f}%"
                )


# SECTION 3: PROJECT INSIGHTS
elif section == "Project Insights":

    st.title(" Project Insights")

    st.write(
        "Explore the dataset, CNN architecture, "
        "model performance, strengths and limitations "
        "of AgriGuard AI. ")

    st.divider()
    

    st.subheader( "Dataset Overview")

    st.write(
        "AgriGuard AI was developed using the TOM2024 "
        "plant disease and pest image dataset from Burkina Faso."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Images", "12,230")

    with col2:
        st.metric("Supported Crops", "3")

    with col3:
        st.metric("Classification Classes", "30")

    st.divider()

    st.markdown("### Image Distribution by Crop")

    crop_col1, crop_col2, crop_col3 = st.columns(3)

    with crop_col1:
        st.metric("🌽 Maize", "4,737")

    with crop_col2:
        st.metric("🍅 Tomato", "4,449")

    with crop_col3:
        st.metric("🧅 Onion", "3,044")


    st.divider()

    # Overall model performance

    st.markdown("### Overall Model Behaviour and Limitation")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
          st.metric("Test Accuracy", "56.99%")
    
    with col2:
          st.metric("Test Loss", "1.4856")
    
    with col3:
        st.metric("Macro F1-score", "0.36")
    
    with col4:
        st.metric("Weighted F1-score", "0.56")
    
    
    st.divider()

    # Overall Chart


# Classification Report: All 30 Classes

    performance_data = {
        "Class": [
            "Maize_Abiotic_disease-D",
            "Maize_Aphids-P",
            "Maize_Curvularia-D",
            "Maize_Healthy_leaf",
            "Maize_Helminthosporiosis-D",
            "Maize_Rust-D",
            "Maize_Spodoptera_frugiperda-P",
            "Maize_Spodotera_frugiperda- A",
            "Maize_Stripe-D",
            "Maize_Virosis-D",
            "Onion_Alternaria_D",
            "Onion_Bulb_blight-D",
            "Onion_Caterpillar-P",
            "Onion_Fusarium-D",
            "Onion_Healthy_leaf",
            "Onion_Virosis-D",
            "Tomato_Bacterial_floundering_d",
            "Tomato_Blossom_end_rot_d",
            "Tomato_Mite_d",
            "Tomato_alternaria_d",
            "Tomato_alternaria_mite_d",
            "Tomato_exces_nitrogen_d",
            "Tomato_fusarium_d",
            "Tomato_healthy_fruit",
            "Tomato_healthy_leaf",
            "Tomato_helicoverpa_armigera_p",
            "Tomato_sunburn_d",
            "Tomato_tomato_late_blight_d",
            "Tomato_tuta_absoluta_p",
            "Tomato_virosis_d"
            ],

        "Precision": [
            0.00, 0.00, 0.70, 0.41, 0.46, 0.31, 0.72, 0.51,
            0.76, 0.27, 0.54, 0.00, 0.67, 0.54, 0.50, 0.72,
            0.20, 0.35, 0.30, 0.06, 0.00, 0.00, 0.00, 0.63,
            0.56, 0.49, 0.78, 0.29, 0.00, 0.61
            ],

        "Recall": [
            0.00, 0.00, 0.54, 0.44, 0.59, 0.25, 0.85, 0.27,
            0.81, 0.13, 0.18, 0.00, 0.76, 0.65, 0.68, 0.44,
            0.40, 0.25, 0.32, 0.02, 0.00, 0.00, 0.00, 0.68,
            0.53, 0.38, 0.70, 0.33, 0.00, 0.64
            ],

        "F1-score": [
            0.00, 0.00, 0.61, 0.42, 0.52, 0.28, 0.78, 0.35,
            0.79, 0.18, 0.28, 0.00, 0.71, 0.59, 0.58, 0.55,
            0.27, 0.29, 0.31, 0.02, 0.00, 0.00, 0.00, 0.66,
            0.54, 0.42, 0.74, 0.31, 0.00, 0.63
            ]}

    performance_df = pd.DataFrame(performance_data)

    # Convert metrics into long format
    performance_long = performance_df.melt(
        id_vars="Class",
        value_vars=["Precision", "Recall", "F1-score"],
        var_name="Metric",
        value_name="Score"
        )

    # Create vertical grouped bar chart
    fig = px.bar(
        performance_long,
        x="Class",
        y="Score",
        color="Metric",
        barmode="group",
        title="Precision, Recall and F1-score Across 30 Classes",
        labels={
            "Class": "Plant Disease / Pest Class",
            "Score": "Performance Score",
            "Metric": "Evaluation Metric"
            },
            hover_data={"Score": ":.2f"})

    fig.update_layout(
        height=750,
        xaxis_tickangle=-90,
        yaxis=dict(
            range=[0, 1],
            title="Performance Score"
            ),
            xaxis_title="Plant Disease / Pest Class",
            legend_title="Evaluation Metrics",
            margin=dict(b=180, t=80),
            template="plotly_white")

    st.plotly_chart(fig, width="stretch")

# Model summary 

    st.divider()

    st.subheader("Model Performance Interpretation")

    st.markdown("""
    ### 1. Overall Model Performance

    The CNN model achieved an overall test accuracy of **57%**
    across 2,448 test images belonging to 30 plant disease and
    pest classification categories.

    This means that the model correctly classified approximately
    57 out of every 100 test images.
    
    The overall accuracy alone does not tell the complete story.
    The precision, recall and F1-score provide additional insight
    into how the model performs across individual classes.

    ### 2. Understanding the Evaluation Metrics

    **Precision **

    Precision measures how often the model's predictions for a
    particular class are correct.

    For example, a high precision score for Maize Stripe means
    that when the model predicts Maize Stripe, it is usually
    correct.

    A low precision score indicates that the model frequently
    assigns images from other classes to that category.

    **Recall**

    Recall measures the model's ability to identify actual
    instances of a particular class.

    For example, a high recall score means the model successfully
    recognizes a large proportion of the actual images belonging
    to that disease or pest category.

    Low recall suggests that the model misses many actual cases.

    **F1-score**

    The F1-score is the harmonic mean of precision and recall.
    It balances both metrics and provides a useful measure of
    classification performance.

    A high F1-score indicates that the model performs reasonably
    well in both identifying a class correctly and finding its
    actual instances.

    For this project, the macro F1-score of 0.36 indicates that
    performance across the 30 categories is inconsistent.

    ### 3. Analysis of the Best-Performing Classes

    Several classes achieved comparatively strong F1-scores:

    - Maize Stripe: 0.79 (438 test images)
    - Maize Spodoptera frugiperda: 0.78 (120 test images)
    - Tomato Sunburn: 0.74 (10 test images)
    - Onion Caterpillar: 0.71 (176 test images)
    - Tomato Healthy Fruit: 0.66 (110 test images)
    - Tomato Virosis: 0.63 (308 test images)
    - Maize Curvularia: 0.61 (52 test images)
    - Onion Fusarium: 0.59 (148 test images)

    These results suggest that the CNN has learned useful visual
    patterns for distinguishing certain plant conditions.

    Maize Stripe achieved the highest F1-score among the
    well-represented classes, with a score of 0.79 across 438
    test images. This provides stronger evidence of its
    classification performance than classes with very small
    test samples.

    Tomato Sunburn also achieved a relatively high F1-score of
    0.74, but this result is based on only 10 test images.
    Therefore, it should be interpreted cautiously.

    ### 4. Analysis of Weakly Performing Classes

    The model struggled with several categories:

    - Maize Abiotic Disease: 0.00
    - Maize Aphids: 0.00
    - Onion Bulb Blight: 0.00
    - Tomato Alternaria Mite: 0.00
    - Tomato Excess Nitrogen: 0.00
    - Tomato Fusarium: 0.00
    - Tomato Tuta Absoluta: 0.00

    Additionally, Tomato Alternaria achieved an F1-score of
    only 0.02 despite having 64 test images.

    These results indicate that the model has difficulty
    recognizing certain disease and pest categories.

    A zero F1-score means that the model did not achieve
    correct classification performance for that class on
    the test set.

    However, some of these categories have very few test
    examples. For instance, Maize Aphids has only one test
    image, while Tomato Alternaria Mite has only two.

    Consequently, their individual scores are based on
    limited evidence and should not be treated as reliable
    estimates of performance on future images.

    ### 5. Effect of Class Imbalance

    Class imbalance is an important consideration in this
    project.

    The number of test images differs considerably across
    the 30 categories. For example:

    - Maize Stripe has 438 test images.
    - Tomato Virosis has 308 test images.
    - Onion Caterpillar has 176 test images.
    - Maize Aphids has only 1 test image.
    - Tomato Alternaria Mite has only 2 test images.

    This difference can affect how well the model learns
    and recognizes individual categories.

    Classes with more training examples generally provide
    the model with more opportunities to learn their
    visual characteristics.

    However, class imbalance alone does not explain every
    poor result. Tomato Alternaria, for example, has 64
    test images but an F1-score of only 0.02.

    This suggests that other factors, such as visual
    similarities between conditions, image quality,
    feature representation and model capacity, may also
    contribute to classification errors.

    ### 6. Macro Average vs Weighted Average

    The classification report produced the following results:

    | Metric | Macro Average | Weighted Average |
    |---|---:|---:|
    | Precision | 0.38 | 0.56 |
    | Recall | 0.36 | 0.57 |
    | F1-score | 0.36 | 0.56 |

    The macro average calculates the average performance
    across all 30 classes while giving each class equal
    importance, regardless of the number of images it contains.

    The weighted average considers the number of test
    images in each class when calculating the overall
    average.

    The difference between the macro F1-score (0.36) and
    weighted F1-score (0.56) is particularly important.

    It indicates that the model performs better when
    considering the larger classes, while its performance
    across all categories is considerably weaker.

    This suggests that the model's overall performance
    is influenced by categories with more test examples.

    ### 7. Model Limitations

    Based on the evaluation results, the following
    limitations were identified:

    **Uneven class performance:** The model performs
    relatively well on certain categories but struggles
    with others.

    **Class imbalance:** Some disease and pest categories
    have substantially fewer examples than others.

    **Limited representation:** Classes with very small
    test samples make it difficult to draw reliable
    conclusions about their generalization performance.

    **Potential visual similarity:** Some plant conditions
    may share similar visual characteristics, making
    classification more challenging.

    **Generalization concerns:** Performance on the test
    dataset does not guarantee the same results when
    the model encounters new images captured under
    different lighting, backgrounds and environmental
    conditions.

    ### 8. Recommended Areas for Improvement

    The following improvements could help address the
    identified limitations:

    1. Collect more images for underrepresented disease
    and pest categories.
    2. Apply class-weighted loss or suitable sampling
    strategies during training.
    3. Experiment with data augmentation to improve
    the diversity of training images.
    4. Evaluate stronger CNN architectures and transfer
    learning approaches.
   
    
    ### 9. Conclusion

    The AgriGuard AI CNN model achieved 57% test accuracy
    and a weighted F1-score of 0.56 across 30 plant disease
    and pest categories.

    The results demonstrate that the model has learned
    useful visual patterns for identifying some plant
    conditions, particularly Maize Stripe, Maize
    Spodoptera frugiperda and Onion Caterpillar.

    However, the macro F1-score of 0.36 highlights
    inconsistent performance across the different
    categories, especially those with limited
    representation.

    Overall, the evaluation provides a useful baseline
    for the AgriGuard AI project and identifies important
    areas for improvement in data representation,
    model optimization and generalization.""")



# Footer display on every pages 
st.divider()


# Add caption
st.caption("CNN-Based Plant Disease & Pest Classification")