import os
import glob
import cv2
import numpy as np
import torch
import torchvision
from PIL import Image
import streamlit as st
from ultralytics import YOLO, SAM

# Import Ingredient & Nutrition Module
try:
    from Incredient_Identification.ingredient_predictor import (
        get_ingredient_nutrition,
        predict_with_model,
        get_predictor,
        get_home_hotel_recipe,
        calculate_custom_nutrition,
        calculate_hotel_proportional
    )
    from Food_Detection.stage2_crop_classifier import (
        load_crop_classifier_with_status,
        classify_crop_stage2,
        fuse_stage1_stage2,
    )
except ImportError:
    import sys
    _proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if os.path.isdir(os.path.join(_proj_root, "Food_Detection")):
        sys.path.insert(0, _proj_root)
        os.chdir(_proj_root)
    else:
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
    from Incredient_Identification.ingredient_predictor import (
        get_ingredient_nutrition,
        predict_with_model,
        get_predictor,
        get_home_hotel_recipe,
        calculate_custom_nutrition,
        calculate_hotel_proportional
    )
    from Food_Detection.stage2_crop_classifier import (
        load_crop_classifier_with_status,
        classify_crop_stage2,
        fuse_stage1_stage2,
    )

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="South Indian Food & Nutrition AI",
    page_icon="🍛",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def load_crop_classifier_state(model_path=None):
    return load_crop_classifier_with_status(model_path)


def load_crop_classifier(model_path=None):
    return load_crop_classifier_state(model_path)[0]


def resolve_stage2_candidates_for_yolo(yolo_model_path: str) -> list[str]:
    """Return version-matched Stage-2 candidate paths for the selected YOLO model."""
    path_str = str(yolo_model_path or "")
    if "Version7" in path_str:
        return [
            "Food_Detection/Models/Food Detection/Version7/food_crop_classifier_v7_best.pt",
            "food_crop_classifier_v7_best.pt",
        ]
    if "Version6" in path_str:
        return [
            "Food_Detection/Models/Food Detection/Version6/food_crop_classifier_v6_best.pt",
            "food_crop_classifier_v6_best.pt",
        ]
    if "Version4" in path_str:
        return [
            "Food_Detection/Models/Food Detection/Version4/food_crop_classifier_v4_best.pt",
            "food_crop_classifier_v4_best.pt",
        ]
    return []


def load_stage2_for_yolo(yolo_model_path: str):
    """Load Stage-2 crop classifier strictly paired with the selected YOLO version."""
    path_str = str(yolo_model_path or "")
    candidates = resolve_stage2_candidates_for_yolo(path_str)
    if not candidates:
        return None, "disabled", "Stage-2 Crop Classifier is only paired with Version 7, Version 6, or Version 4 YOLO."
    existing = next((p for p in candidates if os.path.exists(p)), None)
    if existing is None:
        if "Version7" in path_str:
            return None, "absent_v7", "Stage-2 Crop Classifier weights for Version 7 not found."
        if "Version6" in path_str:
            return None, "absent_v6", "Stage-2 Crop Classifier weights for Version 6 not found."
        return None, "absent", "Stage-2 Crop Classifier weights file not found."
    return load_crop_classifier_state(existing)

# ==========================================
# CUSTOM STYLING
# ==========================================
st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        color: #FF5722;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #607D8B;
        margin-bottom: 1.5rem;
    }
    .food-card {
        background-color: #F8F9FA;
        border-left: 5px solid #FF5722;
        padding: 12px 18px;
        margin-bottom: 10px;
        border-radius: 4px;
        font-size: 1.15rem;
        font-weight: 600;
        color: #212121;
    }
    .badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
        background-color: #FFE0B2;
        color: #E65100;
        margin-left: 8px;
    }
    .ing-chip {
        display: inline-block;
        background: #E8F5E9;
        color: #2E7D32;
        padding: 5px 12px;
        margin: 4px;
        border-radius: 15px;
        font-weight: 600;
        font-size: 0.95rem;
        border: 1px solid #C8E6C9;
    }
    .ing-weight {
        font-weight: 700;
        color: #1B5E20;
        background: #C8E6C9;
        padding: 1px 7px;
        margin-left: 5px;
        border-radius: 10px;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR - SETTINGS & MODEL
# ==========================================
st.sidebar.title("⚙️ AI Model Settings")

# Model paths to search (prioritize Version 8 YOLO26m, Version 8, Version 7, ...)
candidate_models = [
    "Food_Detection/Models/Version8_YOLO26m/food_detection_v8_yolo26m_best.pt",
    "Food_Detection/Models/Version8/food_detection_v8_best.pt",
    "Food_Detection/Models/Food Detection/Version7/food_detection_v7_best.pt",
    "Food_Detection/Models/Food Detection/Version7/best.pt",
    "Food_Detection/Models/Food Detection/Version6/food_detection_v6_best.pt",
    "Food_Detection/Models/Food Detection/Version6/best.pt",
    "Food_Detection/Models/Food Detection/Version4/food_detection_v4_best.pt",
    "Food_Detection/Models/Food Detection/Version4/best.pt",
    "Food_Detection/Models/Food Detection/Version3/food_detection_v3_best.pt",
    "Food_Detection/Models/Food Detection/Version2/food_detection_v2_best.pt",
    "Food_Detection/Models/food_detection_v2_best.pt",
    "Food_Detection/Models/Food Detection/Version1/food_detection_v1_best.pt",
    "Food_Detection/Models/Food Detection/Version1/best.pt",
    "Food_Detection/Models/Food Detection/Version1/food_detection_v1_last.pt",
    "CommonModels/yolov8s.pt",
    "yolov8s.pt",
    "yolov8n.pt"
]

available_models = [m for m in candidate_models if os.path.exists(m)]
if not available_models:
    available_models = ["yolov8s.pt"]

selected_model_path = st.sidebar.selectbox(
    "Select Model 1 (YOLO) Weights:",
    options=available_models,
    index=0,
    help="Select the trained Food Detection model."
)

if "Version8_YOLO26m" in selected_model_path:
    st.sidebar.caption("🚀 Version 8 (YOLO26m) active: YOLO26m @ 800px across 233 classes (Version8_Improved, best at Ep 53).")
elif "Version8" in selected_model_path:
    st.sidebar.caption("🚀 Version 8 active: YOLO11m @ 800px across 233 classes.")
elif "Version7" in selected_model_path:
    st.sidebar.caption("🚀 Version 7 active: YOLO11m @ 800px across 258 classes (South Indian + Chinese/Indo-Chinese).")
elif "Version6" in selected_model_path:
    st.sidebar.caption("🚀 Version 6 active: YOLO11m @ 800px across 233 classes (South Indian & banana-leaf expanded).")
elif "Version4" in selected_model_path:
    st.sidebar.caption("🚀 Version 4 active: YOLO11m @ 800px across 203 visually-distinct classes (multi-dish leaf/thali boosted).")
elif "Version3" in selected_model_path:
    with st.sidebar.expander("📊 Version 3 Model Metrics (Epoch 77 Best)", expanded=False):
        mc1, mc2 = st.columns(2)
        mc1.metric("Precision", "65.2%")
        mc2.metric("Recall", "57.6%")
        mc1.metric("mAP@50", "63.6%")
        mc2.metric("mAP@50-95", "62.4%")
        st.caption("Evaluated across 231 classes (early-stopped at Ep 97; peak at Ep 77).")

crop_classifier, s2_status, s2_msg = load_stage2_for_yolo(selected_model_path)
if s2_status == "loaded":
    val_acc = crop_classifier.get("val_acc")
    if val_acc is not None:
        acc_pct = val_acc * 100.0 if val_acc <= 1.0 else val_acc
        acc_str = f", val_acc={acc_pct:.1f}%"
    else:
        acc_str = ""
    st.sidebar.success(
        f"✅ Stage-2 Crop Classifier Loaded:\n"
        f"`{os.path.basename(crop_classifier['model_path'])}` ({crop_classifier['arch']}{acc_str})"
    )
elif s2_status == "error":
    st.sidebar.warning(f"⚠️ Stage-2 Crop Classifier load error ({s2_msg}) — using single-stage YOLO.")
elif s2_status == "absent_v7":
    st.sidebar.info("ℹ️ Stage-2 Crop Classifier weights for Version 7 not found — using single-stage YOLO.")
elif s2_status == "absent_v6":
    st.sidebar.info("ℹ️ Stage-2 Crop Classifier weights for Version 6 not found — using single-stage YOLO.")
elif s2_status == "disabled":
    st.sidebar.info("ℹ️ Stage-2 Crop Classifier disabled for selected YOLO version — using single-stage YOLO.")
else:
    st.sidebar.info("ℹ️ Stage-2 Crop Classifier weights not found — using single-stage YOLO.")

# Interactive detection parameters for single & multi-food plates
st.sidebar.markdown("---")
st.sidebar.markdown("### 🍽️ Multi-Food & Detection Tuning")
multi_food_mode = st.sidebar.checkbox(
    "Multi-Food Plate Scan (Thali / Combo)",
    value=True,
    help="Scans overlapping zoomed regions of the plate so smaller side dishes, bowls, and chutneys are also detected."
)
shape_seg_mode = st.sidebar.checkbox(
    "🎨 Dish Shape Segmentation (Round / Contour)",
    value=True,
    help="Highlights each dish by its exact round/food shape instead of a square rectangle."
)
CONF_THRESHOLD = st.sidebar.slider(
    "Confidence Threshold:",
    min_value=0.05,
    max_value=0.80,
    value=0.29,
    step=0.01,
    help="Lower this (e.g. 0.15 - 0.25) to catch smaller side dishes, or keep around 0.29 to filter false positives."
)
IOU_THRESHOLD = st.sidebar.slider(
    "Overlap Suppression (IoU):",
    min_value=0.20,
    max_value=0.85,
    value=0.45,
    step=0.05,
    help="Controls how strictly overlapping bounding boxes are merged."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🥗 Model 2 Checkpoint Status")
candidate_m2 = [
    "Incredient_Identification/Models/Ingredient Identification/Version7/ingredient_identification_v7_best.pt",
    "Incredient_Identification/Models/Ingredient Identification/Version7/best.pt",
    "Incredient_Identification/Models/Ingredient Identification/Version6/ingredient_identification_v6_best.pt",
    "Incredient_Identification/Models/Ingredient Identification/Version6/best.pt",
    "Incredient_Identification/Models/Ingredient Identification/Version4/ingredient_identification_v4_best.pt",
    "Incredient_Identification/Models/Ingredient Identification/Version4/best.pt",
    "Incredient_Identification/Models/Ingredient Identification/Version3/ingredient_identification_v3_best.pt",
    "Incredient_Identification/Models/Ingredient Identification/Version3/best.pt",
    "Incredient_Identification/Models/Ingredient Identification/Version2/best.pt",
    "Incredient_Identification/Models/Ingredient Identification/Version2/ingredient_identification_v2_best.pt",
    "Incredient_Identification/Models/Ingredient Identification/Version1/ingredient_identification_v1_best.pt"
]
loaded_m2 = next((p for p in candidate_m2 if os.path.exists(p)), None)
if loaded_m2:
    if "Version7" in loaded_m2:
        v_tag = "Version 7 (258 classes)"
    elif "Version6" in loaded_m2:
        v_tag = "Version 6 (233 classes)"
    elif "Version4" in loaded_m2:
        v_tag = "Version 4 (203 classes)"
    elif "Version3" in loaded_m2:
        v_tag = "Version 3 (231 classes)"
    elif "Version2" in loaded_m2:
        v_tag = "Version 2 (221 classes)"
    else:
        v_tag = "Version 1 (31 classes)"
    st.sidebar.success(f"✅ Model 2 Loaded:\n`{os.path.basename(loaded_m2)}` ({v_tag})")
else:
    st.sidebar.info("ℹ️ Model 2 using Knowledge Base lookup.")

st.sidebar.markdown("---")
st.sidebar.markdown("### ℹ️ About")
st.sidebar.info(
    "**South Indian Food Recognition & Nutrition AI**\n\n"
    "• **Model 1**: Detects food items on plates.\n"
    "• **Model 2**: Predicts ingredients & detailed nutrition facts."
)

# ==========================================
# HOME VS HOTEL COMPONENT HELPER
# ==========================================
COMMON_EXTRA_INGREDIENTS = [
    "-- Select extra ingredient to add --",
    "Extra Pure Desi Ghee",
    "Extra Cooking Oil",
    "Butter",
    "Fried Cashews",
    "Fresh Grated Coconut",
    "Boiled Egg",
    "Chicken Pieces",
    "Mutton Pieces",
    "Paneer Cubes",
    "Curd / Yogurt",
    "White Sugar",
    "Jaggery",
    "Milk",
    "Fried Onion"
]

def render_micronutrients_section(nut, scale_factor=1.0):
    if not nut:
        return
    micro_keys = ['calcium_mg', 'iron_mg', 'vitamin_c_mg', 'sodium_mg', 'potassium_mg', 'vitamin_a_mcg']
    if any(k in nut for k in micro_keys):
        with st.expander("🔬 View Detailed Micronutrients, Vitamins & Minerals (28 Parameters)", expanded=False):
            m1, m2, m3 = st.columns(3)
            with m1:
                st.markdown("##### 🪨 Essential Minerals")
                st.write(f"• **Calcium:** `{round(nut.get('calcium_mg', 0) * scale_factor, 1)} mg`")
                st.write(f"• **Iron:** `{round(nut.get('iron_mg', 0) * scale_factor, 1)} mg`")
                st.write(f"• **Potassium:** `{round(nut.get('potassium_mg', 0) * scale_factor, 1)} mg`")
                st.write(f"• **Sodium:** `{round(nut.get('sodium_mg', 0) * scale_factor, 1)} mg`")
                st.write(f"• **Magnesium:** `{round(nut.get('magnesium_mg', 0) * scale_factor, 1)} mg`")
                st.write(f"• **Zinc:** `{round(nut.get('zinc_mg', 0) * scale_factor, 1)} mg`")
                st.write(f"• **Phosphorus:** `{round(nut.get('phosphorus_mg', 0) * scale_factor, 1)} mg`")
            with m2:
                st.markdown("##### 🍊 Vital Vitamins")
                st.write(f"• **Vitamin A:** `{round(nut.get('vitamin_a_mcg', 0) * scale_factor, 1)} mcg`")
                st.write(f"• **Vitamin C:** `{round(nut.get('vitamin_c_mg', 0) * scale_factor, 1)} mg`")
                st.write(f"• **Vitamin D:** `{round(nut.get('vitamin_d_mcg', 0) * scale_factor, 1)} mcg`")
                st.write(f"• **Vitamin E:** `{round(nut.get('vitamin_e_mg', 0) * scale_factor, 1)} mg`")
                st.write(f"• **Vitamin B1 (Thiamine):** `{round(nut.get('vitamin_b1_thiamine_mg', 0) * scale_factor, 2)} mg`")
                st.write(f"• **Vitamin B6:** `{round(nut.get('vitamin_b6_mg', 0) * scale_factor, 2)} mg`")
                st.write(f"• **Vitamin B9 (Folate):** `{round(nut.get('vitamin_b9_folate_mcg', 0) * scale_factor, 1)} mcg`")
                st.write(f"• **Vitamin B12:** `{round(nut.get('vitamin_b12_mcg', 0) * scale_factor, 2)} mcg`")
            with m3:
                st.markdown("##### 💧 Fats, Sugars & Moisture")
                st.write(f"• **Saturated Fat:** `{round(nut.get('saturated_fat_g', 0) * scale_factor, 1)} g`")
                st.write(f"• **Monounsaturated:** `{round(nut.get('monounsaturated_fat_g', 0) * scale_factor, 1)} g`")
                st.write(f"• **Polyunsaturated:** `{round(nut.get('polyunsaturated_fat_g', 0) * scale_factor, 1)} g`")
                st.write(f"• **Trans Fat:** `{round(nut.get('trans_fat_g', 0) * scale_factor, 2)} g`")
                st.write(f"• **Cholesterol:** `{round(nut.get('cholesterol_mg', 0) * scale_factor, 1)} mg`")
                st.write(f"• **Free Sugar:** `{round(nut.get('sugar_g', 0) * scale_factor, 1)} g`")
                st.write(f"• **Moisture / Water:** `{round(nut.get('water_moisture_g', 0) * scale_factor, 1)} g`")

def render_home_hotel_section(food_name, key_prefix="text"):
    recipe = get_home_hotel_recipe(food_name)
    if not recipe:
        return
    
    st.markdown("---")
    st.markdown("### ⚖️ Preparation Style: 🏠 Home Made vs 🏨 Hotel / Restaurant")
    
    col_sel1, col_sel2 = st.columns([1.2, 1])
    with col_sel1:
        prep_mode = st.radio(
            f"Select Preparation Source for **{food_name}**:",
            ["🏠 Home Made Style", "🏨 Hotel / Restaurant Style"],
            key=f"{key_prefix}_prep_{food_name}",
            horizontal=True
        )
        
    if "🏨 Hotel" in prep_mode:
        hotel = recipe["hotel"]
        base_hotel_wt = float(hotel["total_weight_g"])
        
        with col_sel2:
            typed_hotel_weight = st.number_input(
                f"⚖️ Type Total Hotel Serving Weight (grams):",
                min_value=20.0,
                max_value=2500.0,
                value=base_hotel_wt,
                step=10.0,
                key=f"{key_prefix}_hotel_wt_{food_name}",
                help="Type overall serving weight in grams. The system will proportionally split ingredient weights and calculate nutrition."
            )
            
        # Calculate proportional hotel split
        hotel_calc = calculate_hotel_proportional(food_name, typed_hotel_weight)
        
        banner_scale_text = f" (Scaled {hotel_calc['scale_factor']}x from standard {hotel['total_weight_g']}g)" if hotel_calc['scale_factor'] != 1.0 else ""
        hotel_note = hotel.get("note", "")
        hotel_note_html = f'<p style="margin: 8px 0 0 0; color: #455A64; font-size: 0.9rem;"><i>💡 {hotel_note}</i></p>' if hotel_note else ""
        st.markdown(
            f'<div style="background-color: #EBF3FB; border-left: 5px solid #1E88E5; padding: 14px 18px; border-radius: 6px; margin: 12px 0;">'
            f'<h4 style="color: #0D47A1; margin: 0 0 6px 0;">🏨 Commercial Restaurant / Hotel Analysis</h4>'
            f'<p style="margin: 0; color: #37474F; font-size: 0.95rem;">'
            f'<b>Standard Benchmark:</b> {hotel["portion_desc"]} &nbsp;|&nbsp; '
            f'<b>Overall Serving Weight:</b> <span style="background:#BBDEFB; padding:3px 10px; border-radius:12px; font-weight:bold; color:#0D47A1;">{hotel_calc["total_weight_g"]} g</span>'
            f'{banner_scale_text}'
            f'</p>'
            f'{hotel_note_html}'
            f'</div>',
            unsafe_allow_html=True
        )
        
        st.markdown(f"**Split Ingredients for {int(hotel_calc['total_weight_g'])}g Hotel Serving:**")
        cols = st.columns(min(4, max(1, len(hotel_calc['split_ingredients']))))
        for idx, (ing, wt) in enumerate(hotel_calc['split_ingredients'].items()):
            c = cols[idx % len(cols)]
            with c:
                st.caption(f"🌿 **{ing.replace('_', ' ').title()}**: `{wt} g`")
                
        st.markdown(f"#### 📊 Hotel Nutritional Breakdown ({int(hotel_calc['total_weight_g'])}g)")
        h_nut = hotel_calc["nutrition"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("🔥 Calories", f"{h_nut.get('calories_kcal', 0)} kcal")
        c2.metric("🍗 Protein", f"{h_nut.get('protein_g', 0)} g")
        c3.metric("🍚 Carbs", f"{h_nut.get('carbs_g', h_nut.get('carbohydrates_g', 0))} g")
        c4.metric("🥑 Total Fat", f"{h_nut.get('fat_g', 0)} g")
        c5.metric("🌾 Fiber", f"{h_nut.get('fiber_g', 0)} g")
        
    else:
        home = recipe["home"]
        with col_sel2:
            st.info(f"📌 **Standard Home Portion:** {home['portion_desc']}\n*Baseline Cooked Weight: {home['total_weight_g']}g*")
            
        home_note = home.get("note", "")
        home_note_html = f'<p style="margin: 6px 0 0 0; color: #388E3C; font-size: 0.9rem;"><i>💡 {home_note}</i></p>' if home_note else ""
        st.markdown(
            f'<div style="background-color: #E8F5E9; border-left: 5px solid #43A047; padding: 14px 18px; border-radius: 6px; margin: 12px 0;">'
            f'<h4 style="color: #1B5E20; margin: 0 0 6px 0;">🏠 Traditional Home Cooked Recipe (Customizable)</h4>'
            f'<p style="margin: 0; color: #2E7D32; font-size: 0.95rem;">'
            f'<b>Standard Recipe:</b> {home["portion_desc"]} &nbsp;|&nbsp; '
            f'<i>Type exact ingredient weights below or add additional ingredients.</i>'
            f'</p>'
            f'{home_note_html}'
            f'</div>',
            unsafe_allow_html=True
        )
        
        with st.expander(f"🎛️ Type Ingredient Weights & Add Extra Ingredients ({food_name})", expanded=True):
            st.write("Type your exact ingredient weights in grams below:")
            custom_typed_dict = {}
            ing_cols = st.columns(min(3, max(1, len(home['ingredients']))))
            
            for idx, (ing, base_wt) in enumerate(home['ingredients'].items()):
                c = ing_cols[idx % len(ing_cols)]
                with c:
                    custom_typed_dict[ing] = st.number_input(
                        f"🌱 {ing.replace('_', ' ').title()} (g):",
                        min_value=0.0,
                        max_value=1500.0,
                        value=float(base_wt),
                        step=5.0,
                        key=f"{key_prefix}_type_{food_name}_{ing}"
                    )
            
            st.markdown("---")
            st.markdown("➕ **Add Additional Ingredients (Optional):**")
            col_extra1, col_extra2 = st.columns([1.5, 1])
            with col_extra1:
                selected_extra = st.selectbox(
                    "Choose an additional ingredient to add:",
                    options=COMMON_EXTRA_INGREDIENTS,
                    index=0,
                    key=f"{key_prefix}_extra_sel_{food_name}"
                )
            with col_extra2:
                extra_weight = st.number_input(
                    "Additional Weight (grams):",
                    min_value=0.0,
                    max_value=500.0,
                    value=0.0,
                    step=5.0,
                    key=f"{key_prefix}_extra_wt_{food_name}"
                )
                
            extra_dict = {}
            if selected_extra != "-- Select extra ingredient to add --" and extra_weight > 0:
                extra_dict[selected_extra] = extra_weight
                st.success(f"Added extra: **{selected_extra}** (+{extra_weight}g)")
                
            # Real-time calculation
            custom_res = calculate_custom_nutrition(food_name, custom_typed_dict, extra_dict)
            
            st.markdown("---")
            st.markdown("#### 🥗 Customized Home Nutritional Profile")
            st.write(f"⚖️ **Calculated Overall Cooked Weight:** <span style='background:#C8E6C9; padding:4px 12px; border-radius:12px; font-weight:bold; color:#1B5E20;'>{custom_res['total_weight_g']} g</span> *(Baseline was {home['total_weight_g']} g)*", unsafe_allow_html=True)
            
            c_nut = custom_res["nutrition"]
            h_nut_home = home["nutrition"]
            c1, c2, c3, c4, c5 = st.columns(5)
            
            c_cal = c_nut.get('calories_kcal', 0.0)
            c_prot = c_nut.get('protein_g', 0.0)
            c_carb = c_nut.get('carbs_g', c_nut.get('carbohydrates_g', 0.0))
            c_fat = c_nut.get('fat_g', 0.0)
            c_fib = c_nut.get('fiber_g', 0.0)

            h_cal = h_nut_home.get('calories_kcal', 0.0)
            h_prot = h_nut_home.get('protein_g', 0.0)
            h_carb = h_nut_home.get('carbs_g', h_nut_home.get('carbohydrates_g', 0.0))
            h_fat = h_nut_home.get('fat_g', 0.0)
            h_fib = h_nut_home.get('fiber_g', 0.0)

            cal_delta = round(c_cal - h_cal, 1)
            prot_delta = round(c_prot - h_prot, 1)
            carb_delta = round(c_carb - h_carb, 1)
            fat_delta = round(c_fat - h_fat, 1)
            fib_delta = round(c_fib - h_fib, 1)
            
            c1.metric("🔥 Calories", f"{c_cal} kcal", delta=f"{cal_delta:+g} kcal" if cal_delta != 0 else None)
            c2.metric("🍗 Protein", f"{c_prot} g", delta=f"{prot_delta:+g} g" if prot_delta != 0 else None)
            c3.metric("🍚 Carbs", f"{c_carb} g", delta=f"{carb_delta:+g} g" if carb_delta != 0 else None)
            c4.metric("🥑 Total Fat", f"{c_fat} g", delta=f"{fat_delta:+g} g" if fat_delta != 0 else None)
            c5.metric("🌾 Fiber", f"{c_fib} g", delta=f"{fib_delta:+g} g" if fib_delta != 0 else None)

# ==========================================
# MULTI-FOOD PLATE DETECTION HELPER
# ==========================================
@st.cache_resource
def load_sam_model():
    sam_p = os.path.join("CommonModels", "mobile_sam.pt")
    return SAM(sam_p if os.path.exists(sam_p) else "mobile_sam.pt")

def _is_empty_surface(crop_bgr):
    """Returns True if a detected box looks like empty table, plate rim, or plain green banana leaf."""
    if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 12 or crop_bgr.shape[1] < 12:
        return True
    # Sample inner 70% to avoid plate/bowl border skewing stats
    ch, cw = crop_bgr.shape[:2]
    y1, y2 = max(0, int(ch * 0.15)), min(ch, int(ch * 0.85))
    x1, x2 = max(0, int(cw * 0.15)), min(cw, int(cw * 0.85))
    inner = crop_bgr[y1:y2, x1:x2]
    if inner.size == 0:
        inner = crop_bgr

    lab = cv2.cvtColor(inner, cv2.COLOR_BGR2LAB)
    l_std = float(np.std(lab[:, :, 0]))
    a_std = float(np.std(lab[:, :, 1]))
    b_std = float(np.std(lab[:, :, 2]))
    gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # 1. Flat / uniform background (plain wall, white/dark table, empty steel plate)
    if l_std < 11.0 and (a_std + b_std) < 10.0 and lap_var < 60.0:
        return True

    # 2. Empty green banana leaf (uniform green hue, low color & texture variation)
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    green_mask = (hsv[:, :, 0] >= 32) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 35)
    green_ratio = float(np.mean(green_mask))
    if green_ratio > 0.85 and (a_std + b_std) < 16.0 and l_std < 20.0:
        return True

    return False


def run_food_detection(yolo_model, pil_img, conf_thresh, iou_thresh, multi_food=True, shape_seg=True, imgsz=640, crop_classifier=None):
    """
    Runs YOLO on full image and (optionally) 5 overlapping zoomed plate regions
    so smaller bowls, side dishes, and combo items on a multi-food plate are detected.
    """
    w, h = pil_img.size
    all_boxes = []
    all_scores = []
    all_clses = []
    names = yolo_model.names
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def _valid_box(x1, y1, x2, y2):
        bw, bh = x2 - x1, y2 - y1
        if bw < max(16.0, 0.025 * w) or bh < max(16.0, 0.025 * h):
            return False
        aspect = max(bw / max(1.0, bh), bh / max(1.0, bw))
        if aspect > 5.0:
            return False
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(w, int(x2)), min(h, int(y2))
        if _is_empty_surface(img_bgr[iy1:iy2, ix1:ix2]):
            return False
        return True

    # 1. Full image pass
    full_res = yolo_model.predict(source=pil_img, conf=conf_thresh, iou=iou_thresh, imgsz=imgsz, verbose=False)[0]
    if len(full_res.boxes) > 0:
        for b in full_res.boxes:
            xyxy = b.xyxy[0].cpu()
            if _valid_box(*xyxy.tolist()):
                all_boxes.append(xyxy)
                all_scores.append(float(b.conf[0].cpu()))
                all_clses.append(int(b.cls[0].cpu()))

    # 2. Overlapping quadrant + center tiles (plus 3x2 grid on wide plates/leaves) for Multi-Food Plates
    #    _valid_box() + _is_empty_surface() already filter empty leaf/table edges, so keep tile_conf responsive
    tile_conf = max(conf_thresh, 0.22) if imgsz >= 800 else conf_thresh
    if multi_food and w >= 120 and h >= 120:
        crop_specs = [
            (0, 0, int(w * 0.60), int(h * 0.60)),                  # Top-Left
            (int(w * 0.40), 0, w, int(h * 0.60)),                  # Top-Right
            (0, int(h * 0.40), int(w * 0.60), h),                  # Bottom-Left
            (int(w * 0.40), int(h * 0.40), w, h),                  # Bottom-Right
            (int(w * 0.20), int(h * 0.20), int(w * 0.80), int(h * 0.80)),  # Center
        ]
        if w >= 1.25 * h:
            for ry1, ry2 in ((0.0, 0.58), (0.38, 1.0)):
                for cx1, cx2 in ((0.0, 0.40), (0.28, 0.70), (0.58, 1.0)):
                    crop_specs.append((int(w * cx1), int(h * ry1), int(w * cx2), int(h * ry2)))
        crops = [pil_img.crop(box) for box in crop_specs]
        tile_results = yolo_model.predict(source=crops, conf=tile_conf, iou=iou_thresh, imgsz=imgsz, verbose=False)
        for res, (ox, oy, cx2, cy2) in zip(tile_results, crop_specs):
            cw, ch = cx2 - ox, cy2 - oy
            if len(res.boxes) > 0:
                for b in res.boxes:
                    lx1, ly1, lx2, ly2 = b.xyxy[0].cpu().tolist()
                    # Skip thin edge slivers clipped at an internal crop cut
                    on_internal_cut = (
                        (ox > 0 and lx1 <= 3) or (oy > 0 and ly1 <= 3) or
                        (cx2 < w and lx2 >= cw - 3) or (cy2 < h and ly2 >= ch - 3)
                    )
                    if on_internal_cut and ((lx2 - lx1) < 0.18 * cw or (ly2 - ly1) < 0.18 * ch):
                        continue
                    xyxy = b.xyxy[0].cpu().clone()
                    xyxy[0] += ox
                    xyxy[1] += oy
                    xyxy[2] += ox
                    xyxy[3] += oy
                    if _valid_box(*xyxy.tolist()):
                        all_boxes.append(xyxy)
                        all_scores.append(float(b.conf[0].cpu()))
                        all_clses.append(int(b.cls[0].cpu()))

    if not all_boxes:
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), []

    boxes_t = torch.stack(all_boxes)
    scores_t = torch.tensor(all_scores, dtype=torch.float32)
    cls_t = torch.tensor(all_clses, dtype=torch.int64)

    # Deduplicate same-class overlapping detections
    keep_idx = torchvision.ops.batched_nms(boxes_t, scores_t, cls_t, iou_threshold=iou_thresh)
    boxes_t = boxes_t[keep_idx]
    scores_t = scores_t[keep_idx]
    cls_t = cls_t[keep_idx]

    # Cross-class NMS so a single food item only keeps its highest-confidence prediction
    keep_cross = torchvision.ops.nms(boxes_t, scores_t, iou_threshold=0.45)
    boxes_t = boxes_t[keep_cross]
    scores_t = scores_t[keep_cross]
    cls_t = cls_t[keep_cross]

    # Containment & single-item winner suppression (same-class OR similar-size cross-class overlap)
    order = torch.argsort(scores_t, descending=True).tolist()
    kept_indices = []
    for i in order:
        bx1, by1, bx2, by2 = boxes_t[i].tolist()
        b_area = max(1.0, (bx2 - bx1) * (by2 - by1))
        cid_i = int(cls_t[i].item())
        contained = False
        for j in kept_indices:
            kx1, ky1, kx2, ky2 = boxes_t[j].tolist()
            ix1, iy1 = max(bx1, kx1), max(by1, ky1)
            ix2, iy2 = min(bx2, kx2), min(by2, ky2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                k_area = max(1.0, (kx2 - kx1) * (ky2 - ky1))
                overlap_min = inter / min(b_area, k_area)
                area_ratio = max(b_area, k_area) / min(b_area, k_area)
                if int(cls_t[j].item()) == cid_i and overlap_min >= 0.55:
                    contained = True
                    break
                if int(cls_t[j].item()) != cid_i and overlap_min >= 0.70 and area_ratio <= 3.5 and k_area <= 0.40 * w * h:
                    contained = True
                    break
        if not contained:
            kept_indices.append(i)
    boxes_t = boxes_t[kept_indices]
    scores_t = scores_t[kept_indices]
    cls_t = cls_t[kept_indices]

    # Stage-2 Crop Classification & Confidence Fusion (Version 4)
    fused_names = None
    if crop_classifier is not None and len(names) == len(crop_classifier["class_names"]):
        new_scores = []
        new_clses = []
        fused_names = []
        for box, score, cid in zip(boxes_t, scores_t, cls_t):
            x1_f, y1_f, x2_f, y2_f = box.tolist()
            cid_int = int(cid.item())
            yolo_conf = float(score.item())
            yolo_name = names.get(cid_int, f"Class {cid_int}")
            s2_res = classify_crop_stage2(crop_classifier, pil_img, (x1_f, y1_f, x2_f, y2_f), pad_frac=0.10)
            final_cid, final_name, fused_conf, _ = fuse_stage1_stage2(
                cid_int,
                yolo_name,
                yolo_conf,
                s2_res,
                bundle=crop_classifier,
                yolo_names=names,
            )
            new_clses.append(final_cid)
            new_scores.append(fused_conf)
            fused_names.append(final_name)
        cls_t = torch.tensor(new_clses, dtype=torch.int64)
        scores_t = torch.tensor(new_scores, dtype=torch.float32)

    # Draw clean, non-overlapping shape-based segmentation masks (MobileSAM) or fallback to boxes
    palette = [
        (255, 87, 34), (46, 125, 50), (30, 136, 229), (156, 39, 176),
        (245, 124, 0), (0, 150, 136), (194, 24, 91), (93, 64, 55)
    ]
    thickness = max(2, int(min(w, h) / 260))
    font_scale = max(0.52, min(w, h) / 950.0)

    sam_masks = None
    if shape_seg:
        try:
            sam_model = load_sam_model()
            sam_res = sam_model.predict(source=img_bgr, bboxes=boxes_t.tolist(), verbose=False)[0]
            if sam_res.masks is not None and len(sam_res.masks.data) == len(boxes_t):
                sam_masks = sam_res.masks.data.cpu().numpy()
        except Exception:
            sam_masks = None

    # Build cleaned per-detection masks and sort largest-first so smaller items render cleanly on top
    items_data = []
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for idx, (box, score, cid) in enumerate(zip(boxes_t, scores_t, cls_t)):
        x1, y1, x2, y2 = [int(v) for v in box.tolist()]
        cid_int = int(cid.item())
        conf_pct = float(score.item()) * 100.0
        food_name = fused_names[idx] if fused_names is not None else names.get(cid_int, f"Class {cid_int}")
        box_area = max(1, (x2 - x1) * (y2 - y1))

        clean_mask = None
        mask_area = box_area
        if sam_masks is not None:
            m = cv2.resize((sam_masks[idx] > 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, morph_kernel)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, morph_kernel)
            area_px = int(m.sum())
            if area_px > max(100, int(0.05 * box_area)):
                clean_mask = m
                mask_area = area_px

        items_data.append({
            "box": (x1, y1, x2, y2),
            "cid": cid_int,
            "conf": conf_pct,
            "name": food_name,
            "mask": clean_mask,
            "area": mask_area,
        })

    # Mask-level deduplication & same-place pile merging (prevents 2-3x labels on stacked Idli/Chapati/Rice)
    img_area = max(1, w * h)
    dedup_items = []
    for it in sorted(items_data, key=lambda x: -x["conf"]):
        # Drop tiny low-confidence divider/edge artifacts (e.g., < 1% of image & < 30% conf)
        if it["conf"] < 30.0 and it["area"] < 0.01 * img_area:
            continue
        bx1, by1, bx2, by2 = it["box"]
        bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        b_area = max(1.0, (bx2 - bx1) * (by2 - by1))
        merged_or_dup = False
        for kept in dedup_items:
            kx1, ky1, kx2, ky2 = kept["box"]
            kcx, kcy = (kx1 + kx2) / 2.0, (ky1 + ky2) / 2.0
            k_area = max(1.0, (kx2 - kx1) * (ky2 - ky1))
            ix1, iy1 = max(bx1, kx1), max(by1, ky1)
            ix2, iy2 = min(bx2, kx2), min(by2, ky2)
            box_inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            box_iomin = box_inter / min(b_area, k_area)
            center_inside = (kx1 <= bcx <= kx2 and ky1 <= bcy <= ky2) or (bx1 <= kcx <= bx2 and by1 <= kcy <= by2)

            mask_iomin = 0.0
            mask_iou = 0.0
            if it["mask"] is not None and kept["mask"] is not None:
                m_it = it["mask"] > 0
                m_k = kept["mask"] > 0
                m_inter = int(np.logical_and(m_it, m_k).sum())
                m_union = int(np.logical_or(m_it, m_k).sum())
                mask_iomin = m_inter / max(1, min(it["area"], kept["area"]))
                mask_iou = m_inter / max(1, m_union)

            if kept["cid"] == it["cid"] and (box_iomin >= 0.20 or center_inside or mask_iomin >= 0.15):
                # Merge touching/overlapping same-class pile into the highest-confidence detection
                if it["mask"] is not None and kept["mask"] is not None:
                    kept["mask"] = np.logical_or(kept["mask"] > 0, it["mask"] > 0).astype(np.uint8)
                    kept["area"] = int(kept["mask"].sum())
                merged_or_dup = True
                break
            if kept["cid"] != it["cid"] and (mask_iou >= 0.35 or mask_iomin >= 0.50):
                merged_or_dup = True
                break
        if merged_or_dup:
            continue
        dedup_items.append(it)
    items_data = dedup_items

    # Keep return order by confidence, but render masks largest-to-smallest
    detected_items = [(it["name"], it["conf"]) for it in items_data]
    render_order = sorted(items_data, key=lambda it: -it["area"])

    overlay = img_bgr.copy()
    label_specs = []
    for idx_r, it in enumerate(render_order):
        rgb_col = palette[idx_r % len(palette)]
        bgr_col = (rgb_col[2], rgb_col[1], rgb_col[0])
        x1, y1, x2, y2 = it["box"]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        if it["mask"] is not None:
            m = it["mask"]
            overlay[m > 0] = bgr_col
            contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            # Filter tiny speckle contours and smooth slightly
            valid_cnts = []
            for cnt in contours:
                if cv2.contourArea(cnt) >= max(80.0, 0.03 * it["area"]):
                    eps = 0.004 * cv2.arcLength(cnt, True)
                    valid_cnts.append(cv2.approxPolyDP(cnt, eps, True))
            if valid_cnts:
                cv2.drawContours(img_bgr, valid_cnts, -1, bgr_col, thickness, lineType=cv2.LINE_AA)
                largest_cnt = max(valid_cnts, key=cv2.contourArea)
                mom = cv2.moments(largest_cnt)
                if mom["m00"] > 0:
                    cx = int(mom["m10"] / mom["m00"])
                    cy = int(mom["m01"] / mom["m00"])
        else:
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), bgr_col, thickness)

        label_specs.append((f"{it['name']} {it['conf']:.0f}%", bgr_col, cx, cy))

    if any(it["mask"] is not None for it in render_order):
        img_bgr = cv2.addWeighted(overlay, 0.28, img_bgr, 0.72, 0)

    # Draw crisp, collision-avoiding label pills AFTER blending so text stays sharp
    placed_rects = []
    for label, bgr_col, cx, cy in label_specs:
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        pad_x, pad_y = 8, 6
        bw, bh = tw + pad_x * 2, th + pad_y * 2
        lx = max(4, min(w - bw - 4, cx - bw // 2))
        ly = max(4, min(h - bh - 4, cy - bh // 2))

        # Nudge vertically if overlapping an already-placed label pill
        for step in range(8):
            cand = (lx, ly, lx + bw, ly + bh)
            overlap = any(not (cand[2] < r[0] or cand[0] > r[2] or cand[3] < r[1] or cand[1] > r[3]) for r in placed_rects)
            if not overlap:
                break
            offset = ((step // 2) + 1) * (bh + 6) * (1 if step % 2 == 0 else -1)
            ly = max(4, min(h - bh - 4, (cy - bh // 2) + offset))

        placed_rects.append((lx, ly, lx + bw, ly + bh))
        cv2.rectangle(img_bgr, (lx, ly), (lx + bw, ly + bh), (20, 20, 20), -1)
        cv2.rectangle(img_bgr, (lx, ly), (lx + bw, ly + bh), bgr_col, 2)
        cv2.putText(img_bgr, label, (lx + pad_x, ly + pad_y + th), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2, cv2.LINE_AA)

    annotated_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return annotated_rgb, detected_items

# ==========================================
# MAIN INTERFACE (TABS)
# ==========================================
st.markdown('<div class="main-title">🍛 South Indian Food & Nutrition AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Food Detection, Ingredient Prediction & Automated Nutrition Analysis</div>', unsafe_allow_html=True)

tab_image, tab_text, tab_admin = st.tabs([
    "📸 Food Plate Image Detection (Upload & Analyze)",
    "🥗 Quick Text Test (Food Name ➔ Ingredients & Nutrition)",
    "🛡️ Admin Panel (VPS Collected Data)"
])

# 31 Canonical Dishes List for quick selection
POPULAR_DISHES = [
    "Idly", "Dosa", "Ven Pongal", "Chicken briyani", "Sambar", "Lemon Rice",
    "Chicken 65", "Appam", "Mutton Briyani", "Uzhuntha vadai", "Parupu vada",
    "Koozh", "Kali", "Nei satham", "Sambar satham", "Kaara chutney",
    "Thengai chutney", "Puthina Chutney", "Nandu masala", "Prawn thokku",
    "Beetroot poriyal", "Carrot poriyal", "Boiled Egg", "Paneer briyani",
    "Panner masala", "Veg briyani", "Mushroom briyani", "Paal kolukattai",
    "Poorna kolukattai", "Pidi kolukattai", "Satham"
]

# Dynamic Dishes List: Prioritize all 258 classes from Version 7, fallback to Version 6 / Version 4 / Version 3 / Version 2
dish_map_candidates = [
    "Incredient_Identification/DataSet/Version7 Used Data/dishes_ingredients_map_v7.json",
    "Incredient_Identification/DataSet/Version6 Used Data/dishes_ingredients_map_v6.json",
    "Incredient_Identification/DataSet/Version4 Used Data/dishes_ingredients_map_v4.json",
    "Incredient_Identification/DataSet/Version3 Used Data/dishes_ingredients_map_v3.json",
    "Incredient_Identification/DataSet/Version2 Used Data/dishes_ingredients_map_v2.json",
]
active_dish_map = next((p for p in dish_map_candidates if os.path.exists(p)), None)
if active_dish_map:
    try:
        import json
        with open(active_dish_map, "r", encoding="utf-8") as f:
            dish_dict = json.load(f)
        ALL_DISHES = sorted(list(dish_dict.keys()))
    except Exception:
        ALL_DISHES = POPULAR_DISHES
else:
    ALL_DISHES = POPULAR_DISHES

# ==========================================
# TAB 1: END-TO-END IMAGE DETECTION
# ==========================================
with tab_image:
    st.header("📸 Step 1: Upload Food Image ➔ Detect Dish & Analyze Nutrition")
    st.write("Upload a food plate image or pick a test sample below. Model 1 identifies the dishes, and Model 2 analyzes Home/Hotel ingredients and nutrition:")

    # Model loader (cached)
    @st.cache_resource
    def load_yolo_model(model_path):
        return YOLO(model_path)

    try:
        yolo_model = load_yolo_model(selected_model_path)
    except Exception as e:
        st.error(f"Error loading YOLO model: {e}")
        yolo_model = None

    # Sample Images Selector (Prioritize Version 7 / Version 6 / Version 5 / Version 4 / Version 3 multi-dish & test images, fallback to V2/V1)
    sample_dirs = [
        "Food_Detection/DataSet/Version8_Improved/yolo_detection/images/test",
        "Food_Detection/DataSet/SouthIndian_V8_Training_Data/images/test",
        "Food_Detection/DataSet/Version7_Final_Training_Data/images/test",
        "Food_Detection/DataSet/Version7 Used Data/images/test",
        "Food_Detection/DataSet/Version6 Used Data/images/test",
        "Food_Detection/DataSet/Version5 Used Data/images/test",
        "Food_Detection/DataSet/Version4 Used Data/images/test",
        "Food_Detection/DataSet/Version3 Used Data/images/test",
        "Food_Detection/DataSet/Version2 Used Data/images/test",
        "Food_Detection/DataSet/Version1 Used Data/images/test"
    ]
    sample_files = []
    active_sample_dir = None
    for sd in sample_dirs:
        if os.path.exists(sd):
            v3_multi = sorted(glob.glob(os.path.join(sd, "v3_*.jpg")))
            other_jpg = sorted(glob.glob(os.path.join(sd, "*.jpg")))
            f_list = v3_multi[:15] + [f for f in other_jpg if f not in v3_multi[:15]][:10]
            if f_list:
                sample_files = f_list[:25]
                active_sample_dir = sd
                break

    selected_sample = None
    if sample_files:
        sample_names = ["-- Or choose a sample image --"] + [os.path.basename(f) for f in sample_files]
        choice = st.selectbox(f"Quick test with sample dataset images ({os.path.basename(os.path.dirname(os.path.dirname(active_sample_dir)))}):", sample_names, index=0)
        if choice != "-- Or choose a sample image --":
            selected_sample = os.path.join(active_sample_dir, choice)

    # Main File Uploader
    uploaded_file = st.file_uploader(
        "📤 Upload a Food Image (JPG, PNG, WebP):",
        type=["jpg", "jpeg", "png", "webp"]
    )

    image_to_process = None
    if uploaded_file is not None:
        image_to_process = Image.open(uploaded_file).convert("RGB")
    elif selected_sample is not None:
        image_to_process = Image.open(selected_sample).convert("RGB")

    if image_to_process is not None and yolo_model is not None:
        st.markdown("---")
        with st.spinner("🔍 Scanning plate for single & multiple food items..."):
            infer_imgsz = 800 if ("Version8" in selected_model_path or "Version7" in selected_model_path or "Version6" in selected_model_path or "Version4" in selected_model_path) else 640
            if "Version7" in selected_model_path or "Version6" in selected_model_path:
                annotated_rgb, detected_items = run_food_detection(
                    yolo_model,
                    image_to_process,
                    CONF_THRESHOLD,
                    IOU_THRESHOLD,
                    multi_food=multi_food_mode,
                    shape_seg=shape_seg_mode,
                    imgsz=infer_imgsz,
                    crop_classifier=crop_classifier,
                )
            else:
                annotated_rgb, detected_items = run_food_detection(
                    yolo_model,
                    image_to_process,
                    CONF_THRESHOLD,
                    IOU_THRESHOLD,
                    multi_food=multi_food_mode,
                    shape_seg=shape_seg_mode,
                    imgsz=infer_imgsz,
                    crop_classifier=crop_classifier if "Version4" in selected_model_path else None,
                )

        col1, col2 = st.columns([1, 1])
        with col1:
            st.subheader("📷 Original Image")
            st.image(image_to_process, width="stretch")
        with col2:
            st.subheader("🎯 Detected Food Items")
            st.image(annotated_rgb, width="stretch")

        st.markdown("---")
        st.subheader("🍽️ Detection Results & Plate Adjustment")

        detected_unique = []
        if len(detected_items) > 0:
            # Keep highest confidence per dish for clean ordering
            best_conf = {}
            for food_name, conf_val in detected_items:
                if food_name not in best_conf or conf_val > best_conf[food_name]:
                    best_conf[food_name] = conf_val
            detected_unique = sorted(best_conf.keys(), key=lambda k: -best_conf[k])

            st.success(f"**Detected {len(detected_items)} food region(s) ({len(detected_unique)} unique dish(es)):** {', '.join(detected_unique)}")

            cols = st.columns(min(3, len(detected_items)))
            for idx, (food, conf) in enumerate(detected_items):
                col = cols[idx % len(cols)]
                with col:
                    st.markdown(
                        f'<div class="food-card">🍽️ {food}<span class="badge">{conf:.1f}%</span></div>',
                        unsafe_allow_html=True
                    )
        else:
            st.warning("⚠️ No food items detected automatically. Try lowering the Confidence Threshold in the left sidebar, or select dishes manually below.")

        # Allow user to add missed side dishes or remove false detections on multi-food plates
        selectable_options = sorted(list(set(ALL_DISHES) | set(detected_unique)))
        unique_foods = st.multiselect(
            "➕ Adjust Plate Items (add any missed side dishes or remove extras):",
            options=selectable_options,
            default=detected_unique,
            help="If a multi-food plate has a small chutney, sambar, or side dish that was missed, add it here to include it in the total plate nutrition."
        )

        if unique_foods:
            # Total Plate Nutrition Summary when 2+ dishes are present
            if len(unique_foods) > 1:
                tot_cal = tot_prot = tot_carb = tot_fat = tot_fib = 0.0
                for f_item in unique_foods:
                    p_item = predict_with_model(f_item)
                    if p_item and p_item.get("nutrition"):
                        n_item = p_item["nutrition"]
                        tot_cal += float(n_item.get("calories_kcal", 0.0))
                        tot_prot += float(n_item.get("protein_g", 0.0))
                        tot_carb += float(n_item.get("carbs_g", n_item.get("carbohydrates_g", 0.0)))
                        tot_fat += float(n_item.get("fat_g", 0.0))
                        tot_fib += float(n_item.get("fiber_g", 0.0))

                st.markdown("---")
                st.subheader(f"🍱 Total Plate Nutrition Summary ({len(unique_foods)} Dishes Combined)")
                tc1, tc2, tc3, tc4, tc5 = st.columns(5)
                tc1.metric("🔥 Total Calories", f"{round(tot_cal, 1)} kcal")
                tc2.metric("🍗 Total Protein", f"{round(tot_prot, 1)} g")
                tc3.metric("🍚 Total Carbs", f"{round(tot_carb, 1)} g")
                tc4.metric("🥑 Total Fat", f"{round(tot_fat, 1)} g")
                tc5.metric("🌾 Total Fiber", f"{round(tot_fib, 1)} g")

            # Ingredient & Nutrition breakdown for detected items
            st.markdown("---")
            st.subheader("🥗 Step 2 & 3: Ingredient Breakdown & Home vs. Hotel Analysis")
            for food in unique_foods:
                pred_res = predict_with_model(food)
                if pred_res:
                    weight_badge = pred_res.get('weight_range_desc', f"~{pred_res.get('estimated_weight_g', 200)}g")
                    reg_disp = pred_res.get('regional_name')
                    reg_title = f" — {reg_disp}" if reg_disp and reg_disp != food else ""
                    with st.expander(f"🍲 **{food}**{reg_title} | ⚖️ Standard Portion Weight: {weight_badge}", expanded=True):
                        
                        # Typeable Portion Weight Control
                        base_std_wt = float(pred_res.get('estimated_weight_g', 200))
                        col_w1, col_w2 = st.columns([1.2, 1.8])
                        with col_w1:
                            typed_std_wt = st.number_input(
                                f"⚖️ Type Portion Weight (grams) for **{food}**:",
                                min_value=10.0,
                                max_value=2500.0,
                                value=base_std_wt,
                                step=10.0,
                                key=f"type_std_wt_tab1_{food}",
                                help="Type any overall portion weight. Ingredients and nutrition recalculate proportionally."
                            )
                        with col_w2:
                            scale_factor = typed_std_wt / base_std_wt if base_std_wt > 0 else 1.0
                            if scale_factor != 1.0:
                                st.info(f"⚡ Proportional Scaling Active: **{scale_factor:.2f}x** from standard baseline ({int(base_std_wt)}g)")

                        st.markdown(f"**🌿 Predicted Ingredients & Gram Weights ({int(typed_std_wt)}g):**")
                        chips_html = "".join([
                            f'<span class="ing-chip">🌱 {ing[0]} <span class="ing-weight">{round(ing[2] * scale_factor, 1)}g</span></span>' if len(ing) >= 3 and ing[2] > 0
                            else f'<span class="ing-chip">🌱 {ing[0]}</span>'
                            for ing in pred_res["predicted_ingredients"]
                        ])
                        st.markdown(chips_html, unsafe_allow_html=True)

                        # Scaled Nutrition
                        nut = pred_res["nutrition"]
                        b_cal = nut.get('calories_kcal', 0.0)
                        b_prot = nut.get('protein_g', 0.0)
                        b_carb = nut.get('carbs_g', nut.get('carbohydrates_g', 0.0))
                        b_fat = nut.get('fat_g', 0.0)
                        b_fib = nut.get('fiber_g', 0.0)

                        scaled_cal = round(b_cal * scale_factor, 1)
                        scaled_prot = round(b_prot * scale_factor, 1)
                        scaled_carb = round(b_carb * scale_factor, 1)
                        scaled_fat = round(b_fat * scale_factor, 1)
                        scaled_fib = round(b_fib * scale_factor, 1)

                        c1, c2, c3, c4, c5 = st.columns(5)
                        cal_diff = round(scaled_cal - b_cal, 1)
                        prot_diff = round(scaled_prot - b_prot, 1)
                        carb_diff = round(scaled_carb - b_carb, 1)
                        fat_diff = round(scaled_fat - b_fat, 1)
                        fib_diff = round(scaled_fib - b_fib, 1)

                        with c1:
                            st.metric("🔥 Calories", f"{scaled_cal} kcal", delta=f"{cal_diff:+g} kcal" if cal_diff != 0 else None)
                        with c2:
                            st.metric("🍗 Protein", f"{scaled_prot} g", delta=f"{prot_diff:+g} g" if prot_diff != 0 else None)
                        with c3:
                            st.metric("🍚 Carbs", f"{scaled_carb} g", delta=f"{carb_diff:+g} g" if carb_diff != 0 else None)
                        with c4:
                            st.metric("🥑 Fat", f"{scaled_fat} g", delta=f"{fat_diff:+g} g" if fat_diff != 0 else None)
                        with c5:
                            st.metric("🌾 Fiber", f"{scaled_fib} g", delta=f"{fib_diff:+g} g" if fib_diff != 0 else None)

                        st.info(f"💡 **Dietary Profile:** {pred_res['health_benefits']}")

                        # Extended Micronutrient & Vitamin Breakdown
                        render_micronutrients_section(nut, scale_factor=scale_factor)

                        # Home vs Hotel Analysis with typed weights & extra ingredients
                        render_home_hotel_section(food, key_prefix=f"tab_img_{food}")

# ==========================================
# TAB 2: MODEL 2 TEXT TEST
# ==========================================
with tab_text:
    st.header("🥗 Test Model 2: Food Name ➔ Ingredients & Nutrition")
    st.write("Type any South Indian dish name or pick from the list below to test **Model 2** directly:")

    col_input1, col_input2 = st.columns([2, 1])
    with col_input1:
        typed_food = st.text_input(
            "⌨️ Enter Food Name:",
            value="",
            placeholder="e.g. Masala dosa, Poori, Momos, Pani puri, Vada pav, Chicken biryani...",
            help=f"Type any food name from the {len(ALL_DISHES)} food categories."
        )
    with col_input2:
        selected_dish = st.selectbox(
            f"📋 Or Choose from {len(ALL_DISHES)} Dishes:",
            options=["-- Select a dish --"] + ALL_DISHES,
            index=0
        )

    # Determine input food
    target_food = typed_food.strip() if typed_food.strip() else (selected_dish if selected_dish != "-- Select a dish --" else None)

    col_btn, col_mode = st.columns([1, 2])
    with col_btn:
        run_prediction = st.button("🔍 Predict Ingredients & Nutrition", type="primary", width="stretch")

    with col_mode:
        m2_label = os.path.basename(loaded_m2) if loaded_m2 else "ingredient_identification_v6_best.pt"
        model_mode = st.radio(
            "Inference Engine:",
            [f"🧠 PyTorch Model ({m2_label})", "📚 Ground Truth Database"],
            horizontal=True
        )

    if (run_prediction or target_food) and target_food:
        st.markdown("---")
        
        with st.spinner(f"Analyzing {target_food}..."):
            if "PyTorch" in model_mode:
                result = predict_with_model(target_food)
            else:
                raw_info = get_ingredient_nutrition(target_food)
                if raw_info:
                    result = {
                        "source": "Ground Truth Database",
                        "food_name": target_food,
                        "regional_name": raw_info.get("regional_name", target_food),
                        "category": raw_info.get("category", "South Indian"),
                        "portion_size": raw_info.get("portion_size", "~150g"),
                        "predicted_ingredients": [(ing.replace('_', ' ').title(), 1.0) for ing in (raw_info.get("main_ingredients") or raw_info.get("ingredients") or [])],
                        "nutrition": raw_info.get("nutrition", {}),
                        "health_benefits": raw_info.get("health_benefits", f"{raw_info.get('diet_type', '')} | {raw_info.get('fitness_goal', '')}"),
                        "cooking_method": raw_info.get("cooking_method", raw_info.get("food_state", "Traditional Preparation"))
                    }
                else:
                    result = None

        if result:
            weight_badge = result.get('weight_range_desc', result.get('portion_size', ''))
            reg_disp = result.get('regional_name')
            reg_text = f" — *{reg_disp}*" if reg_disp and reg_disp != result['food_name'] else ""
            st.success(f"**Identified Dish:** {result['food_name']}{reg_text} ({result.get('category', 'Food')})")
            st.caption(f"Engine: `{result['source']}` | ⚖️ Standard Serving Weight: `{weight_badge}`")

            # Typeable Portion Weight Control
            base_std_wt = float(result.get('estimated_weight_g', 200))
            col_tw1, col_tw2 = st.columns([1.2, 1.8])
            with col_tw1:
                typed_std_wt = st.number_input(
                    f"⚖️ Type Portion Weight (grams) for **{result['food_name']}**:",
                    min_value=10.0,
                    max_value=2500.0,
                    value=base_std_wt,
                    step=10.0,
                    key=f"type_std_wt_tab2_{result['food_name']}",
                    help="Type any overall portion weight. Ingredients and nutrition recalculate proportionally."
                )
            with col_tw2:
                scale_factor = typed_std_wt / base_std_wt if base_std_wt > 0 else 1.0
                if scale_factor != 1.0:
                    st.info(f"⚡ Proportional Scaling Active: **{scale_factor:.2f}x** from standard baseline ({int(base_std_wt)}g)")

            # 1. Ingredients section
            st.subheader(f"🌿 Predicted Ingredients & Gram Weights ({int(typed_std_wt)}g)")
            chips_html = "".join([
                f'<span class="ing-chip">🌱 {ing[0]} <span class="ing-weight">{round(ing[2] * scale_factor, 1)}g</span></span>' if len(ing) >= 3 and ing[2] > 0
                else f'<span class="ing-chip">🌱 {ing[0]}</span>'
                for ing in result["predicted_ingredients"]
            ])
            st.markdown(chips_html, unsafe_allow_html=True)

            # 2. Nutrition Facts Cards
            st.markdown("---")
            st.subheader(f"📊 Nutritional Profile ({int(typed_std_wt)}g serving)")
            nut = result["nutrition"]
            b_cal = nut.get('calories_kcal', 0.0)
            b_prot = nut.get('protein_g', 0.0)
            b_carb = nut.get('carbs_g', nut.get('carbohydrates_g', 0.0))
            b_fat = nut.get('fat_g', 0.0)
            b_fib = nut.get('fiber_g', 0.0)

            scaled_cal = round(b_cal * scale_factor, 1)
            scaled_prot = round(b_prot * scale_factor, 1)
            scaled_carb = round(b_carb * scale_factor, 1)
            scaled_fat = round(b_fat * scale_factor, 1)
            scaled_fib = round(b_fib * scale_factor, 1)

            cal_diff = round(scaled_cal - b_cal, 1)
            prot_diff = round(scaled_prot - b_prot, 1)
            carb_diff = round(scaled_carb - b_carb, 1)
            fat_diff = round(scaled_fat - b_fat, 1)
            fib_diff = round(scaled_fib - b_fib, 1)

            n1, n2, n3, n4, n5 = st.columns(5)
            with n1:
                st.metric("🔥 Calories", f"{scaled_cal} kcal", delta=f"{cal_diff:+g} kcal" if cal_diff != 0 else None)
            with n2:
                st.metric("🍗 Protein", f"{scaled_prot} g", delta=f"{prot_diff:+g} g" if prot_diff != 0 else None)
            with n3:
                st.metric("🍚 Carbohydrates", f"{scaled_carb} g", delta=f"{carb_diff:+g} g" if carb_diff != 0 else None)
            with n4:
                st.metric("🥑 Total Fat", f"{scaled_fat} g", delta=f"{fat_diff:+g} g" if fat_diff != 0 else None)
            with n5:
                st.metric("🌾 Dietary Fiber", f"{scaled_fib} g", delta=f"{fib_diff:+g} g" if fib_diff != 0 else None)

            # 3. Dietary & Health Profile
            st.markdown("---")
            col_h1, col_h2 = st.columns([1, 1])
            with col_h1:
                st.info(f"💡 **Dietary & Health Profile:**\n\n{result['health_benefits']}")
            with col_h2:
                st.info(f"🍳 **Cooking Method:**\n\n{result['cooking_method']}")

            # Extended Micronutrient & Vitamin Breakdown
            render_micronutrients_section(nut, scale_factor=scale_factor)

            # 4. Home vs Hotel Analysis & Dynamic Customization
            render_home_hotel_section(result["food_name"], key_prefix="tab_txt")
        else:
            st.error(f"❌ Could not find ingredient profile for '{target_food}'. Please check spelling or select from the dishes dropdown.")


# ==========================================
# TAB 3: LOCAL ADMIN PANEL (VPS COLLECTED DATA)
# ==========================================
with tab_admin:
    import base64
    import io
    import requests as _req

    st.subheader("🛡️ Admin Panel — VPS Captured Images & Gemini Annotations")
    st.caption("Local-only admin view for reviewing real-world photos uploaded/captured on the live app and their background Gemini YOLO labels.")

    col_api, col_lim, col_btn = st.columns([2.2, 0.8, 1.0])
    with col_api:
        vps_api_url = st.text_input("Cloud API Base URL", value="https://spi-aftersales.com/food-api", key="admin_vps_url").rstrip("/")
    with col_lim:
        fetch_limit = st.number_input("Max Records", min_value=10, max_value=500, value=50, step=10, key="admin_limit")
    with col_btn:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        refresh_admin = st.button("🔄 Refresh VPS Data", use_container_width=True, key="admin_refresh")

    try:
        stats_r = _req.get(f"{vps_api_url}/collected-stats", timeout=10)
        list_r = _req.get(f"{vps_api_url}/collected-list", params={"limit": int(fetch_limit)}, timeout=15)
        if stats_r.status_code == 200 and list_r.status_code == 200:
            s_data = stats_r.json()
            l_data = list_r.json().get("items", [])

            m1, m2, m3 = st.columns(3)
            m1.metric("📷 Collected Images", s_data.get("images", 0))
            m2.metric("🏷️ Gemini YOLO Labels", s_data.get("gemini_labels", 0))
            m3.metric("🔑 Gemini Auto-Labeler", "Active" if s_data.get("gemini_key_configured") else "Not Configured")

            if st.button("📥 Sync All VPS Collected Images & Labels to Local `collected_dataset_vps/`", key="admin_sync_local"):
                local_img_dir = os.path.join("collected_dataset_vps", "images")
                local_lbl_dir = os.path.join("collected_dataset_vps", "labels")
                os.makedirs(local_img_dir, exist_ok=True)
                os.makedirs(local_lbl_dir, exist_ok=True)
                synced = 0
                for rec in l_data:
                    sid = rec.get("id")
                    if not sid:
                        continue
                    ir = _req.get(f"{vps_api_url}/collected-item/{sid}", timeout=20)
                    if ir.status_code == 200:
                        idata = ir.json()
                        with open(os.path.join(local_img_dir, f"{sid}.jpg"), "wb") as f_out:
                            f_out.write(base64.b64decode(idata["image_base64"]))
                        if idata.get("label_text"):
                            with open(os.path.join(local_lbl_dir, f"{sid}.txt"), "w", encoding="utf-8") as l_out:
                                l_out.write(idata["label_text"])
                        synced += 1
                st.success(f"Synced {synced} sample(s) to `collected_dataset_vps/`.")

            if l_data:
                import pandas as pd
                df_rows = [{
                    "id": r.get("id"),
                    "timestamp": r.get("timestamp"),
                    "model": r.get("model_version"),
                    "model_boxes": len(r.get("model_items", [])),
                    "gemini_boxes": r.get("gemini_boxes", 0),
                    "gemini_status": r.get("gemini_status"),
                    "has_label": r.get("has_label", False),
                } for r in l_data]
                st.dataframe(pd.DataFrame(df_rows), use_container_width=True, hide_index=True)

                sample_ids = [r["id"] for r in l_data if r.get("id")]
                st.markdown("#### 🗑️ Manage / Delete Collected Samples")
                select_all_del = st.checkbox("Select all listed samples", key="admin_del_all")
                del_ids = st.multiselect(
                    "Select multiple samples to delete from VPS:",
                    options=sample_ids,
                    default=sample_ids if select_all_del else [],
                    key="admin_del_select",
                )
                if st.button(f"🗑️ Delete Selected ({len(del_ids)}) from VPS", disabled=len(del_ids) == 0, key="admin_del_btn"):
                    del_r = _req.post(f"{vps_api_url}/collected-delete", json={"ids": del_ids}, timeout=20)
                    if del_r.status_code == 200:
                        d_info = del_r.json()
                        st.success(f"Deleted {d_info.get('count', 0)} sample(s) from VPS.")
                        st.rerun()
                    else:
                        st.error(f"Delete failed (HTTP {del_r.status_code}): {del_r.text[:200]}")

                chosen_id = st.selectbox("Select Sample to Inspect", sample_ids, key="admin_sample_select")
                if chosen_id:
                    item_r = _req.get(f"{vps_api_url}/collected-item/{chosen_id}", timeout=20)
                    if item_r.status_code == 200:
                        idata = item_r.json()
                        raw_pil = Image.open(io.BytesIO(base64.b64decode(idata["image_base64"]))).convert("RGB")
                        ann_bgr = cv2.cvtColor(np.array(raw_pil), cv2.COLOR_RGB2BGR)
                        ih, iw = ann_bgr.shape[:2]
                        names_map = {str(k): v for k, v in (idata.get("names") or {}).items()}
                        lbl_lines = [ln.strip() for ln in (idata.get("label_text") or "").splitlines() if ln.strip()]
                        parsed_lbls = []
                        for ln in lbl_lines:
                            parts = ln.split()
                            if len(parts) < 5:
                                continue
                            cid_s = parts[0]
                            xc, yc, bw, bh = map(float, parts[1:5])
                            x1 = int((xc - bw / 2.0) * iw)
                            y1 = int((yc - bh / 2.0) * ih)
                            x2 = int((xc + bw / 2.0) * iw)
                            y2 = int((yc + bh / 2.0) * ih)
                            cname = names_map.get(cid_s, f"Class {cid_s}")
                            cv2.rectangle(ann_bgr, (x1, y1), (x2, y2), (34, 197, 94), 2)
                            cv2.putText(ann_bgr, cname, (x1, max(20, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (34, 197, 94), 2)
                            parsed_lbls.append({"class_id": cid_s, "class_name": cname, "xc": xc, "yc": yc, "w": bw, "h": bh})

                        c_left, c_right = st.columns(2)
                        with c_left:
                            st.markdown("**📷 Uploaded / Captured Image**")
                            st.image(raw_pil, use_container_width=True)
                        with c_right:
                            st.markdown(f"**🏷️ Gemini Auto-Annotations ({len(parsed_lbls)} boxes)**")
                            st.image(cv2.cvtColor(ann_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

                        rec_meta = next((r for r in l_data if r.get("id") == chosen_id), {})
                        c_m1, c_m2 = st.columns(2)
                        with c_m1:
                            st.markdown("**🤖 Shown Model Predictions:**")
                            st.json(rec_meta.get("model_items", []))
                        with c_m2:
                            st.markdown("**📄 Saved Gemini YOLO `.txt` Labels:**")
                            st.code(idata.get("label_text") or "(No label saved yet)", language="text")
            else:
                st.info("No uploaded/captured samples recorded on VPS yet.")
        else:
            st.warning(f"Could not fetch VPS stats/list (HTTP {stats_r.status_code}/{list_r.status_code}).")
    except Exception as admin_exc:
        st.error(f"Failed connecting to VPS Admin endpoints: {admin_exc}")
