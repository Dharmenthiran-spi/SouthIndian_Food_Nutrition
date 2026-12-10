"""
Ingredient Identification & Nutrition Version 6 — 233-Class Dataset Builder
Reads Incredient_Identification/DataSet/Version4 Used Data (read-only),
filters out the 16 non-YOLO gym-only items, re-indexes Pesarattu (214 -> 219),
adds 29 new South Indian & banana-leaf dishes (total 30 new classes 203..232),
and outputs all 8 aligned V6 files in Incredient_Identification/DataSet/Version6 Used Data/.
"""

import json
import os
import pandas as pd
import yaml

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ING_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(ING_ROOT, ".."))

V4_DIR = os.path.join(ING_ROOT, "DataSet", "Version4 Used Data")
V6_DIR = os.path.join(ING_ROOT, "DataSet", "Version6 Used Data")
FD_V5_YAML = os.path.join(REPO_ROOT, "Food_Detection", "DataSet", "Version5 Used Data", "dataset.yaml")
FD_V6_YAML = os.path.join(REPO_ROOT, "Food_Detection", "DataSet", "Version6 Used Data", "dataset.yaml")

NUT_TARGETS = [
    "calories_kcal", "protein_g", "carbohydrates_g", "fat_g", "fiber_g",
    "sugar_g", "sodium_mg", "potassium_mg", "calcium_mg", "iron_mg", "vitamin_c_mg",
]

MASTER_COLS = [
    "food_id", "food_name", "category", "group_category", "diet_type", "fitness_goal",
    "calories_kcal", "protein_g", "carbohydrates_g", "fat_g", "fiber_g", "sugar_g",
    "net_carbs_g", "saturated_fat_g", "monounsaturated_fat_g", "polyunsaturated_fat_g",
    "trans_fat_g", "cholesterol_mg", "sodium_mg", "potassium_mg", "calcium_mg",
    "iron_mg", "magnesium_mg", "zinc_mg", "phosphorus_mg", "vitamin_a_mcg",
    "vitamin_c_mg", "vitamin_d_mcg", "vitamin_e_mg", "vitamin_b1_thiamine_mg",
    "vitamin_b6_mg", "vitamin_b9_folate_mcg", "vitamin_b12_mcg", "water_moisture_g",
    "ingredients",
]

FULL_NUT_KEYS = MASTER_COLS[6:34]

SPLIT_COLS = [
    "food_id", "food_name", "category", "recipe_type",
    "ingredients_tokens", "ingredients_display",
] + NUT_TARGETS

# Canonical 233-class list (0..202 exact V5 YOLO order + 203..232 SPEC §3.2)
CANONICAL_233_NAMES = [
    # 0..202 (V5 YOLO exact order)
    "Idli", "Dosa", "Masala dosa", "Ragi dosa", "Ragi koozh", "Pongal", "Upma",
    "Appam", "Puttu", "Idiyappam", "Adai", "Chapati", "Parotta", "Rice",
    "Lemon rice", "Curd rice", "Tomato rice", "Sambar rice", "Rasam rice",
    "Pulao", "Kichadi", "Sambar", "Rasam", "Dal", "Kootu", "Poriyal", "Avial",
    "Kurma", "Paneer butter masala", "Palak paneer", "Chana masala", "Rajma",
    "Vegetable curry", "Mushroom curry", "Vegetable pulao", "Vegetable fried rice",
    "Mixed vegetable salad", "Mixed sprouts", "Chickpea salad", "Protein salad",
    "Black chana", "Horse gram", "Boiled chickpeas", "Kidney beans", "Lentils",
    "Soybeans", "Green peas", "Sundal", "Chicken curry", "Chicken 65",
    "Chicken fry", "Chicken biryani", "Tandoori chicken", "Chicken tikka",
    "Grilled chicken", "Chicken kebab", "Burger", "Pizza", "Mutton curry",
    "Mutton biryani", "Fish curry", "Fish fry", "Grilled fish", "Prawn masala",
    "Prawn fry", "Crab curry", "Egg boiled", "Egg omelette", "Egg bhurji",
    "Egg dosa", "Sandwich", "Wraps", "Shawarma", "Tacos", "Pasta", "Macaroni",
    "Noodles", "Fried rice", "French fries", "Nachos", "Hot dogs", "Carrot",
    "Beetroot", "Cucumber", "Tomato", "Onion", "Potato", "Sweet potato",
    "Broccoli", "Cauliflower", "Spinach", "Amaranth leaves", "Cabbage", "Beans",
    "Capsicum", "Pumpkin", "Bottle gourd", "Bitter gourd", "Drumstick",
    "Brinjal", "Mushroom", "Apple", "Banana", "Mango", "Orange", "Papaya",
    "Pineapple", "Watermelon", "Muskmelon", "Guava", "Grapes", "Pomegranate",
    "Kiwi", "Dragon fruit", "Strawberry", "Blueberry", "Avocado", "Jackfruit",
    "Dates", "Fig", "Sapota", "Custard apple", "Coconut", "Mixed fruit salad",
    "Almonds", "Cashews", "Walnuts", "Pistachios", "Peanuts", "Hazelnuts",
    "Brazil nuts", "Macadamia nuts", "Pecans", "Chia seeds", "Flax seeds",
    "Pumpkin seeds", "Sunflower seeds", "Sesame seeds", "Watermelon seeds",
    "Melon seeds", "Hemp seeds", "Basil seeds", "Poppy seeds", "Milk", "Curd",
    "Paneer", "Cheese", "Butter", "Ghee", "Oatmeal", "Cornflakes", "Muesli",
    "Granola", "Peanut butter", "Boiled corn", "Popcorn", "Samosa", "Vada",
    "Bajji", "Bonda", "Murukku", "Biscuits", "Payasam", "Halwa", "Laddu",
    "Gulab jamun", "Rasgulla", "Kheer", "Ice cream", "Cake", "Brownies",
    "Dark chocolate", "Dates-based sweets", "Water", "Tender coconut water",
    "Buttermilk", "Lassi", "Filter coffee", "Tea", "Green tea", "Lemon juice",
    "Fresh fruit juices", "Sugarcane juice", "Soft drinks", "Energy drinks",
    "Creatine", "Protein bars", "Poori", "Chutney", "Momos", "Pani puri",
    "Jalebi", "Vada pav", "Pav", "Naan", "Cutlet", "Poha", "Appalam",
    "Beetroot poriyal", "Carrot poriyal", "Coconut chutney", "Tomato chutney",
    "Mint chutney",
    # 203..232 (30 New South Indian & Banana-Leaf Classes)
    "Pickle", "Inji puli", "Banana chips", "Sharkara varatti", "Pachadi",
    "Pulissery", "Vathal kuzhambu", "Erissery", "Olan", "Keerai poriyal",
    "Potato poriyal", "Vazhakkai varuval", "Podi", "Uttapam", "Paniyaram",
    "Rava dosa", "Pesarattu", "Tamarind rice", "Coconut rice", "Bisibelebath",
    "Kothu parotta", "Curd vada", "Set dosa", "Mirchi bajji", "Punugulu",
    "Pappu", "Rava kesari", "Mysore pak", "Unniyappam", "Kozhukattai",
]


def _normalize_weights(weight_map: dict, target_total_g: float) -> dict:
    """Scale ingredient weights cleanly to sum to target_total_g while preserving non-uniform culinary ratios."""
    raw_sum = sum(weight_map.values())
    if raw_sum <= 0:
        return weight_map
    scale = target_total_g / raw_sum
    scaled = {k: round(v * scale, 1) for k, v in weight_map.items()}
    diff = round(target_total_g - sum(scaled.values()), 1)
    if abs(diff) > 0:
        # Adjust the primary (heaviest) ingredient by the small rounding remainder
        primary_key = max(scaled, key=lambda k: scaled[k])
        scaled[primary_key] = round(max(0.5, scaled[primary_key] + diff), 1)
    return scaled


def _build_full_nutrition(
    cal, p, c, f, fib, sug, sod, pot, calc, iron, vitc,
    *, chol=0.0, mag=26.0, zinc=0.7, phos=65.0, vita=18.0, vitd=0.0,
    vite=0.7, vitb1=0.11, vitb6=0.12, vitb9=26.0, vitb12=0.0, water=55.0,
    sat_ratio=0.32, mono_ratio=0.45, poly_ratio=0.23,
):
    return {
        "calories_kcal": round(float(cal), 1),
        "protein_g": round(float(p), 1),
        "carbohydrates_g": round(float(c), 1),
        "fat_g": round(float(f), 1),
        "fiber_g": round(float(fib), 1),
        "sugar_g": round(float(sug), 1),
        "net_carbs_g": round(max(0.0, float(c) - float(fib)), 1),
        "saturated_fat_g": round(float(f) * sat_ratio, 2),
        "monounsaturated_fat_g": round(float(f) * mono_ratio, 2),
        "polyunsaturated_fat_g": round(float(f) * poly_ratio, 2),
        "trans_fat_g": 0.0,
        "cholesterol_mg": round(float(chol), 1),
        "sodium_mg": round(float(sod), 1),
        "potassium_mg": round(float(pot), 1),
        "calcium_mg": round(float(calc), 1),
        "iron_mg": round(float(iron), 1),
        "magnesium_mg": round(float(mag), 1),
        "zinc_mg": round(float(zinc), 1),
        "phosphorus_mg": round(float(phos), 1),
        "vitamin_a_mcg": round(float(vita), 1),
        "vitamin_c_mg": round(float(vitc), 1),
        "vitamin_d_mcg": round(float(vitd), 1),
        "vitamin_e_mg": round(float(vite), 1),
        "vitamin_b1_thiamine_mg": round(float(vitb1), 2),
        "vitamin_b6_mg": round(float(vitb6), 2),
        "vitamin_b9_folate_mcg": round(float(vitb9), 1),
        "vitamin_b12_mcg": round(float(vitb12), 2),
        "water_moisture_g": round(float(water), 1),
    }


# Authentic South Indian culinary definitions for all 30 new classes (203..232)
NEW_V6_FOODS = {
    "Pickle": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Light Snack / Side",
        "cooking_method": "Sun-Cured & Oil-Tempered",
        "food_state": "Preserved/Spiced",
        "portion_desc_home": "1 tbsp (~30g) (Home Style)",
        "portion_desc_hotel": "1.5 tbsp (~40g) (Restaurant / Mess Style)",
        "home_weight_g": 30,
        "hotel_weight_g": 40,
        "home_weights": {
            "raw_mango": 18.0, "sesame_oil": 4.5, "chilli_powder": 2.5,
            "mustard_seeds": 1.2, "fenugreek_seeds": 0.6, "garlic": 1.2,
            "asafoetida": 0.3, "turmeric": 0.4, "salt": 1.3,
        },
        "hotel_weights": {
            "raw_mango": 21.0, "sesame_oil": 9.5, "chilli_powder": 3.2,
            "mustard_seeds": 1.4, "fenugreek_seeds": 0.8, "garlic": 1.5,
            "asafoetida": 0.3, "turmeric": 0.5, "salt": 1.8,
        },
        "adjustable_keys": ["raw_mango", "sesame_oil", "chilli_powder", "salt"],
        "nutrition": _build_full_nutrition(
            188.0, 2.2, 11.4, 14.8, 2.6, 3.8, 1650.0, 210.0, 38.0, 2.1, 12.0,
            mag=24.0, zinc=0.4, phos=42.0, vita=48.0, vite=1.8, water=52.0,
            sat_ratio=0.15, mono_ratio=0.42, poly_ratio=0.43,
        ),
    },
    "Inji puli": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Slow Simmered & Tempered",
        "food_state": "Thick Paste/Relish",
        "portion_desc_home": "1 small ladle (~30g) (Home Style)",
        "portion_desc_hotel": "1 sadya ladle (~40g) (Restaurant / Sadya Style)",
        "home_weight_g": 30,
        "hotel_weight_g": 40,
        "home_weights": {
            "ginger": 10.5, "tamarind": 6.5, "jaggery": 6.0, "green_chilli": 2.0,
            "coconut_oil": 2.5, "curry_leaves": 0.8, "mustard_seeds": 0.6,
            "fenugreek_seeds": 0.4, "salt": 0.7,
        },
        "hotel_weights": {
            "ginger": 12.5, "tamarind": 8.0, "jaggery": 9.5, "green_chilli": 2.4,
            "coconut_oil": 4.5, "curry_leaves": 1.0, "mustard_seeds": 0.7,
            "fenugreek_seeds": 0.5, "salt": 0.9,
        },
        "adjustable_keys": ["ginger", "tamarind", "jaggery", "coconut_oil"],
        "nutrition": _build_full_nutrition(
            215.0, 1.9, 36.0, 7.2, 2.8, 24.5, 580.0, 340.0, 52.0, 2.4, 6.5,
            mag=36.0, zinc=0.5, phos=48.0, vita=16.0, vite=0.8, water=48.0,
            sat_ratio=0.78, mono_ratio=0.12, poly_ratio=0.10,
        ),
    },
    "Banana chips": {
        "category": "South Indian",
        "group_category": "Breakfast & Snacks",
        "diet_type": "Vegetarian",
        "fitness_goal": "High Energy / Calorie Surplus",
        "cooking_method": "Thinly Sliced & Deep-Fried in Coconut Oil",
        "food_state": "Crispy/Deep-fried",
        "portion_desc_home": "1 small bowl (~40g) (Home Style)",
        "portion_desc_hotel": "1 pack (~55g) (Bakery / Sadya Style)",
        "home_weight_g": 40,
        "hotel_weight_g": 55,
        "home_weights": {
            "raw_banana": 27.5, "coconut_oil": 11.4, "turmeric": 0.4, "salt": 0.7,
        },
        "hotel_weights": {
            "raw_banana": 35.0, "coconut_oil": 18.4, "turmeric": 0.6, "salt": 1.0,
        },
        "adjustable_keys": ["raw_banana", "coconut_oil", "salt"],
        "nutrition": _build_full_nutrition(
            519.0, 2.3, 58.4, 31.6, 4.9, 1.8, 320.0, 536.0, 18.0, 1.3, 7.0,
            mag=76.0, zinc=0.4, phos=56.0, vita=32.0, vite=1.2, water=4.5,
            sat_ratio=0.82, mono_ratio=0.10, poly_ratio=0.08,
        ),
    },
    "Sharkara varatti": {
        "category": "South Indian",
        "group_category": "Desserts & Sweets",
        "diet_type": "Vegetarian",
        "fitness_goal": "High Energy / Occasional Treat",
        "cooking_method": "Deep-Fried & Jaggery-Glazed",
        "food_state": "Crispy/Jaggery-Coated",
        "portion_desc_home": "1 small serving (~45g) (Home Style)",
        "portion_desc_hotel": "1 sadya serving (~60g) (Bakery / Sadya Style)",
        "home_weight_g": 45,
        "hotel_weight_g": 60,
        "home_weights": {
            "raw_banana": 23.0, "jaggery": 11.5, "coconut_oil": 7.5,
            "rice_flour": 1.2, "ginger": 0.9, "cardamom": 0.5, "cumin": 0.4,
        },
        "hotel_weights": {
            "raw_banana": 28.0, "jaggery": 18.0, "coconut_oil": 10.5,
            "rice_flour": 1.5, "ginger": 1.0, "cardamom": 0.5, "cumin": 0.5,
        },
        "adjustable_keys": ["raw_banana", "jaggery", "coconut_oil"],
        "nutrition": _build_full_nutrition(
            468.0, 2.1, 68.5, 20.8, 3.6, 26.0, 85.0, 440.0, 34.0, 2.2, 4.5,
            mag=58.0, zinc=0.4, phos=50.0, vita=22.0, vite=0.9, water=6.5,
            sat_ratio=0.80, mono_ratio=0.12, poly_ratio=0.08,
        ),
    },
    "Pachadi": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Weight Loss / Fat Loss",
        "cooking_method": "Steamed & Folded in Spiced Curd",
        "food_state": "Creamy/Chilled",
        "portion_desc_home": "1 katori (~100g) (Home Style)",
        "portion_desc_hotel": "1 sadya cup (~125g) (Restaurant / Sadya Style)",
        "home_weight_g": 100,
        "hotel_weight_g": 125,
        "home_weights": {
            "curd": 48.0, "cucumber": 26.0, "fresh_grated_coconut": 16.0,
            "pineapple": 4.0, "green_chilli": 1.8, "mustard_seeds": 1.2,
            "curry_leaves": 0.8, "coconut_oil": 1.4, "salt": 0.8,
        },
        "hotel_weights": {
            "curd": 56.0, "cucumber": 28.0, "fresh_grated_coconut": 24.0,
            "pineapple": 8.0, "green_chilli": 2.0, "mustard_seeds": 1.5,
            "curry_leaves": 1.0, "coconut_oil": 3.5, "salt": 1.0,
        },
        "adjustable_keys": ["curd", "cucumber", "fresh_grated_coconut", "pineapple"],
        "nutrition": _build_full_nutrition(
            98.0, 3.2, 7.6, 6.2, 1.8, 4.4, 210.0, 195.0, 86.0, 0.7, 9.5,
            chol=8.0, mag=22.0, zinc=0.5, phos=76.0, vita=28.0, vitb12=0.35, water=78.0,
            sat_ratio=0.68, mono_ratio=0.22, poly_ratio=0.10,
        ),
    },
    "Pulissery": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Simmered Buttermilk-Coconut Curry",
        "food_state": "Cooked/Gravy",
        "portion_desc_home": "1 bowl (~140g) (Home Style)",
        "portion_desc_hotel": "1 bowl (~170g) (Restaurant / Mess Style)",
        "home_weight_g": 140,
        "hotel_weight_g": 170,
        "home_weights": {
            "buttermilk": 62.0, "curd": 26.0, "ash_gourd": 24.0,
            "fresh_grated_coconut": 16.0, "green_chilli": 2.4, "cumin": 1.2,
            "turmeric": 0.8, "mustard_seeds": 1.4, "fenugreek_seeds": 0.6,
            "curry_leaves": 1.2, "coconut_oil": 3.2, "salt": 1.2,
        },
        "hotel_weights": {
            "buttermilk": 70.0, "curd": 34.0, "ash_gourd": 26.0,
            "fresh_grated_coconut": 23.0, "green_chilli": 2.8, "cumin": 1.5,
            "turmeric": 1.0, "mustard_seeds": 1.6, "fenugreek_seeds": 0.8,
            "curry_leaves": 1.4, "coconut_oil": 6.4, "salt": 1.5,
        },
        "adjustable_keys": ["buttermilk", "ash_gourd", "fresh_grated_coconut", "coconut_oil"],
        "nutrition": _build_full_nutrition(
            92.0, 2.9, 6.2, 6.4, 1.4, 3.1, 245.0, 185.0, 82.0, 0.8, 5.2,
            chol=7.0, mag=20.0, zinc=0.5, phos=72.0, vita=24.0, vitb12=0.30, water=81.0,
            sat_ratio=0.72, mono_ratio=0.19, poly_ratio=0.09,
        ),
    },
    "Vathal kuzhambu": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Slow-Reduced Tamarind Gravy",
        "food_state": "Cooked/Thick Gravy",
        "portion_desc_home": "1 small bowl (~100g) (Home Style)",
        "portion_desc_hotel": "1 bowl (~125g) (Restaurant / Mess Style)",
        "home_weight_g": 100,
        "hotel_weight_g": 125,
        "home_weights": {
            "tamarind": 24.0, "shallots": 32.0, "sun_dried_turkey_berry": 12.0,
            "sambar_powder": 7.5, "sesame_oil": 14.0, "jaggery": 4.0,
            "mustard_seeds": 1.5, "fenugreek_seeds": 1.0, "curry_leaves": 1.5,
            "asafoetida": 0.5, "salt": 2.0,
        },
        "hotel_weights": {
            "tamarind": 28.0, "shallots": 35.0, "sun_dried_turkey_berry": 14.0,
            "sambar_powder": 9.5, "sesame_oil": 25.0, "jaggery": 6.0,
            "mustard_seeds": 1.8, "fenugreek_seeds": 1.2, "curry_leaves": 1.6,
            "asafoetida": 0.6, "salt": 2.3,
        },
        "adjustable_keys": ["tamarind", "shallots", "sesame_oil", "sambar_powder"],
        "nutrition": _build_full_nutrition(
            174.0, 2.8, 16.5, 11.2, 3.6, 6.4, 520.0, 295.0, 46.0, 2.3, 6.0,
            mag=32.0, zinc=0.6, phos=54.0, vita=36.0, vite=1.6, water=64.0,
            sat_ratio=0.16, mono_ratio=0.42, poly_ratio=0.42,
        ),
    },
    "Erissery": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Boiled & Roasted-Coconut Tempered",
        "food_state": "Cooked/Semi-Dry",
        "portion_desc_home": "1 katori (~110g) (Home Style)",
        "portion_desc_hotel": "1 sadya cup (~135g) (Restaurant / Sadya Style)",
        "home_weight_g": 110,
        "hotel_weight_g": 135,
        "home_weights": {
            "pumpkin": 48.0, "cowpeas": 22.0, "fresh_grated_coconut": 26.0,
            "cumin": 1.5, "turmeric": 0.8, "dry_red_chilli": 1.5,
            "mustard_seeds": 1.4, "curry_leaves": 1.5, "coconut_oil": 6.0, "salt": 1.3,
        },
        "hotel_weights": {
            "pumpkin": 55.0, "cowpeas": 24.0, "fresh_grated_coconut": 36.0,
            "cumin": 1.8, "turmeric": 1.0, "dry_red_chilli": 1.8,
            "mustard_seeds": 1.6, "curry_leaves": 1.8, "coconut_oil": 10.5, "salt": 1.5,
        },
        "adjustable_keys": ["pumpkin", "cowpeas", "fresh_grated_coconut", "coconut_oil"],
        "nutrition": _build_full_nutrition(
            138.0, 4.4, 14.2, 7.4, 4.1, 2.8, 225.0, 315.0, 36.0, 1.8, 6.5,
            mag=42.0, zinc=0.9, phos=88.0, vita=145.0, vite=0.9, vitb9=48.0, water=71.0,
            sat_ratio=0.80, mono_ratio=0.11, poly_ratio=0.09,
        ),
    },
    "Olan": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Weight Loss / Fat Loss",
        "cooking_method": "Gentle Simmer in Coconut Milk",
        "food_state": "Cooked/Stew",
        "portion_desc_home": "1 katori (~120g) (Home Style)",
        "portion_desc_hotel": "1 sadya bowl (~145g) (Restaurant / Sadya Style)",
        "home_weight_g": 120,
        "hotel_weight_g": 145,
        "home_weights": {
            "ash_gourd": 58.0, "cowpeas": 22.0, "coconut_milk": 31.0,
            "green_chilli": 2.0, "curry_leaves": 1.5, "coconut_oil": 4.2, "salt": 1.3,
        },
        "hotel_weights": {
            "ash_gourd": 65.0, "cowpeas": 24.0, "coconut_milk": 44.0,
            "green_chilli": 2.4, "curry_leaves": 1.8, "coconut_oil": 6.3, "salt": 1.5,
        },
        "adjustable_keys": ["ash_gourd", "cowpeas", "coconut_milk", "coconut_oil"],
        "nutrition": _build_full_nutrition(
            94.0, 3.3, 9.8, 4.9, 2.7, 1.9, 195.0, 240.0, 28.0, 1.3, 7.5,
            mag=34.0, zinc=0.7, phos=70.0, vita=12.0, vite=0.6, vitb9=38.0, water=79.0,
            sat_ratio=0.82, mono_ratio=0.10, poly_ratio=0.08,
        ),
    },
    "Keerai poriyal": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Weight Loss / Fat Loss",
        "cooking_method": "Stir-Fried Greens with Coconut",
        "food_state": "Cooked/Stir-fried",
        "portion_desc_home": "1 katori (~100g) (Home Style)",
        "portion_desc_hotel": "1 serving (~120g) (Restaurant / Mess Style)",
        "home_weight_g": 100,
        "hotel_weight_g": 120,
        "home_weights": {
            "spinach": 42.0, "amaranth_leaves": 30.0, "fresh_grated_coconut": 14.0,
            "garlic": 3.5, "urad_dal": 3.0, "mustard_seeds": 1.5,
            "dry_red_chilli": 1.2, "coconut_oil": 3.6, "salt": 1.2,
        },
        "hotel_weights": {
            "spinach": 46.0, "amaranth_leaves": 34.0, "fresh_grated_coconut": 20.0,
            "garlic": 4.0, "urad_dal": 3.5, "mustard_seeds": 1.8,
            "dry_red_chilli": 1.5, "coconut_oil": 7.7, "salt": 1.5,
        },
        "adjustable_keys": ["spinach", "amaranth_leaves", "fresh_grated_coconut", "coconut_oil"],
        "nutrition": _build_full_nutrition(
            86.0, 3.8, 6.4, 5.1, 3.6, 0.9, 215.0, 420.0, 138.0, 3.4, 24.0,
            mag=68.0, zinc=0.8, phos=62.0, vita=310.0, vite=1.9, vitb9=92.0, water=79.0,
            sat_ratio=0.72, mono_ratio=0.17, poly_ratio=0.11,
        ),
    },
    "Potato poriyal": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Pan-Roasted & Tempered",
        "food_state": "Cooked/Pan-roasted",
        "portion_desc_home": "1 katori (~100g) (Home Style)",
        "portion_desc_hotel": "1 serving (~125g) (Restaurant / Mess Style)",
        "home_weight_g": 100,
        "hotel_weight_g": 125,
        "home_weights": {
            "potato": 70.0, "onion": 14.0, "oil": 6.5, "urad_dal": 2.5,
            "mustard_seeds": 1.5, "turmeric": 0.8, "dry_red_chilli": 1.8,
            "curry_leaves": 1.4, "salt": 1.5,
        },
        "hotel_weights": {
            "potato": 82.0, "onion": 16.0, "oil": 15.0, "urad_dal": 3.0,
            "mustard_seeds": 1.8, "turmeric": 1.0, "dry_red_chilli": 2.4,
            "curry_leaves": 1.8, "salt": 2.0,
        },
        "adjustable_keys": ["potato", "onion", "oil"],
        "nutrition": _build_full_nutrition(
            142.0, 2.4, 21.0, 5.6, 2.6, 1.4, 260.0, 385.0, 22.0, 1.1, 14.0,
            mag=28.0, zinc=0.5, phos=62.0, vita=18.0, vite=0.9, vitb6=0.25, water=67.0,
            sat_ratio=0.22, mono_ratio=0.48, poly_ratio=0.30,
        ),
    },
    "Vazhakkai varuval": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Tawa-Roasted Spiced Slices",
        "food_state": "Cooked/Pan-fried",
        "portion_desc_home": "1 serving (~100g) (Home Style)",
        "portion_desc_hotel": "1 serving (~125g) (Restaurant / Mess Style)",
        "home_weight_g": 100,
        "hotel_weight_g": 125,
        "home_weights": {
            "raw_banana": 76.0, "oil": 10.5, "garlic": 4.0, "fennel": 1.8,
            "turmeric": 1.0, "dry_red_chilli": 2.8, "curry_leaves": 2.2, "salt": 1.7,
        },
        "hotel_weights": {
            "raw_banana": 88.0, "oil": 21.0, "garlic": 4.5, "fennel": 2.2,
            "turmeric": 1.2, "dry_red_chilli": 3.5, "curry_leaves": 2.5, "salt": 2.1,
        },
        "adjustable_keys": ["raw_banana", "oil", "garlic"],
        "nutrition": _build_full_nutrition(
            182.0, 2.0, 24.5, 8.8, 3.2, 1.6, 285.0, 410.0, 24.0, 1.3, 12.0,
            mag=36.0, zinc=0.4, phos=52.0, vita=26.0, vite=1.2, vitb6=0.28, water=61.0,
            sat_ratio=0.24, mono_ratio=0.46, poly_ratio=0.30,
        ),
    },
    "Podi": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Dry-Roasted & Ground with Oil",
        "food_state": "Spiced Powder/Paste",
        "portion_desc_home": "1 tbsp (~20g) (Home Style)",
        "portion_desc_hotel": "1.5 tbsp (~30g) (Restaurant / Mess Style)",
        "home_weight_g": 20,
        "hotel_weight_g": 30,
        "home_weights": {
            "urad_dal": 6.8, "chana_dal": 5.2, "sesame_seeds": 2.2,
            "dry_red_chilli": 2.0, "sesame_oil": 2.0, "garlic": 0.6,
            "curry_leaves": 0.4, "asafoetida": 0.2, "salt": 0.6,
        },
        "hotel_weights": {
            "urad_dal": 9.0, "chana_dal": 6.8, "sesame_seeds": 2.8,
            "dry_red_chilli": 2.8, "sesame_oil": 6.2, "garlic": 0.8,
            "curry_leaves": 0.5, "asafoetida": 0.3, "salt": 0.8,
        },
        "adjustable_keys": ["urad_dal", "chana_dal", "sesame_oil", "dry_red_chilli"],
        "nutrition": _build_full_nutrition(
            418.0, 16.4, 38.5, 22.0, 8.4, 2.2, 740.0, 560.0, 145.0, 5.2, 1.5,
            mag=112.0, zinc=2.4, phos=260.0, vita=42.0, vite=2.4, vitb9=85.0, water=5.0,
            sat_ratio=0.18, mono_ratio=0.42, poly_ratio=0.40,
        ),
    },
    "Uttapam": {
        "category": "South Indian",
        "group_category": "Breakfast & Snacks",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Griddle-Cooked Fermented Batter",
        "food_state": "Cooked/Pan-griddled",
        "portion_desc_home": "1 uttapam (~140g) (Home Style)",
        "portion_desc_hotel": "1 large uttapam (~175g) (Restaurant / Tiffin Style)",
        "home_weight_g": 140,
        "hotel_weight_g": 175,
        "home_weights": {
            "dosa_batter": 96.0, "onion": 18.0, "tomato": 12.0,
            "green_chilli": 2.5, "coriander": 2.5, "curry_leaves": 1.5,
            "oil": 6.0, "salt": 1.5,
        },
        "hotel_weights": {
            "dosa_batter": 116.0, "onion": 24.0, "tomato": 14.0,
            "green_chilli": 3.0, "coriander": 3.0, "curry_leaves": 1.5,
            "oil": 11.5, "salt": 2.0,
        },
        "adjustable_keys": ["dosa_batter", "onion", "tomato", "oil"],
        "nutrition": _build_full_nutrition(
            184.0, 4.6, 30.5, 4.8, 2.1, 2.4, 290.0, 185.0, 34.0, 1.7, 7.5,
            mag=34.0, zinc=0.8, phos=78.0, vita=22.0, vite=0.7, vitb9=32.0, water=56.0,
            sat_ratio=0.26, mono_ratio=0.46, poly_ratio=0.28,
        ),
    },
    "Paniyaram": {
        "category": "South Indian",
        "group_category": "Breakfast & Snacks",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Aebleskiver Pan-Seared",
        "food_state": "Cooked/Crispy Outside",
        "portion_desc_home": "5 pieces (~120g) (Home Style)",
        "portion_desc_hotel": "6 pieces (~150g) (Restaurant / Tiffin Style)",
        "home_weight_g": 120,
        "hotel_weight_g": 150,
        "home_weights": {
            "dosa_batter": 84.0, "onion": 16.0, "chana_dal": 4.5, "urad_dal": 3.5,
            "mustard_seeds": 1.5, "green_chilli": 2.0, "curry_leaves": 1.5,
            "oil": 5.8, "salt": 1.2,
        },
        "hotel_weights": {
            "dosa_batter": 100.0, "onion": 20.0, "chana_dal": 5.5, "urad_dal": 4.0,
            "mustard_seeds": 1.8, "green_chilli": 2.5, "curry_leaves": 1.7,
            "oil": 13.0, "salt": 1.5,
        },
        "adjustable_keys": ["dosa_batter", "onion", "oil"],
        "nutrition": _build_full_nutrition(
            204.0, 5.1, 31.0, 6.4, 2.0, 1.5, 310.0, 165.0, 36.0, 1.8, 3.0,
            mag=32.0, zinc=0.8, phos=82.0, vita=12.0, vite=0.8, vitb9=30.0, water=52.0,
            sat_ratio=0.25, mono_ratio=0.46, poly_ratio=0.29,
        ),
    },
    "Rava dosa": {
        "category": "South Indian",
        "group_category": "Breakfast & Snacks",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Thin Griddle-Crisped Semolina Crepe",
        "food_state": "Cooked/Crispy",
        "portion_desc_home": "1 rava dosa (~140g) (Home Style)",
        "portion_desc_hotel": "1 large crispy rava dosa (~170g) (Restaurant / Tiffin Style)",
        "home_weight_g": 140,
        "hotel_weight_g": 170,
        "home_weights": {
            "roasted_semolina": 48.0, "rice_flour": 34.0, "maida_refined_flour": 14.0,
            "curd": 14.0, "onion": 14.0, "cumin": 1.8, "black_pepper": 1.2,
            "green_chilli": 2.0, "curry_leaves": 1.5, "ghee": 4.0, "oil": 4.0, "salt": 1.5,
        },
        "hotel_weights": {
            "roasted_semolina": 54.0, "rice_flour": 38.0, "maida_refined_flour": 18.0,
            "curd": 15.0, "onion": 16.0, "cumin": 2.0, "black_pepper": 1.5,
            "green_chilli": 2.5, "curry_leaves": 1.5, "ghee": 9.5, "oil": 10.0, "salt": 2.0,
        },
        "adjustable_keys": ["roasted_semolina", "rice_flour", "ghee", "oil"],
        "nutrition": _build_full_nutrition(
            238.0, 4.9, 36.2, 8.2, 1.8, 1.4, 340.0, 130.0, 32.0, 1.5, 2.5,
            chol=10.0, mag=26.0, zinc=0.7, phos=74.0, vita=28.0, vite=0.9, water=45.0,
            sat_ratio=0.38, mono_ratio=0.40, poly_ratio=0.22,
        ),
    },
    "Pesarattu": {
        "category": "South Indian",
        "group_category": "High Protein / Gym Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Muscle Gain / Fat Loss",
        "cooking_method": "Griddle-Cooked Whole Green Moong Crepe",
        "food_state": "Cooked/Pan-griddled",
        "portion_desc_home": "1 dosa (~130g) (Home Style)",
        "portion_desc_hotel": "1 large dosa (~160g) (Restaurant / Tiffin Style)",
        "home_weight_g": 130,
        "hotel_weight_g": 160,
        "home_weights": {
            "green_moong_dal": 78.0, "raw_rice": 18.0, "onion": 16.0,
            "ginger": 4.5, "green_chilli": 3.0, "cumin": 1.8,
            "oil": 7.2, "salt": 1.5,
        },
        "hotel_weights": {
            "green_moong_dal": 88.0, "raw_rice": 22.0, "onion": 20.0,
            "ginger": 5.0, "green_chilli": 3.5, "cumin": 2.0,
            "oil": 17.5, "salt": 2.0,
        },
        "adjustable_keys": ["green_moong_dal", "raw_rice", "onion", "oil"],
        "nutrition": _build_full_nutrition(
            168.0, 8.5, 24.0, 4.2, 4.8, 1.5, 285.0, 310.0, 42.0, 2.1, 2.5,
            mag=46.0, zinc=1.1, phos=112.0, vita=14.0, vite=0.6, vitb9=68.0, water=54.0,
            sat_ratio=0.22, mono_ratio=0.46, poly_ratio=0.32,
        ),
    },
    "Tamarind rice": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "High Energy / Calorie Surplus",
        "cooking_method": "Tempered Tamarind Paste Folded with Rice",
        "food_state": "Cooked/Seasoned",
        "portion_desc_home": "1 bowl (~180g) (Home Style)",
        "portion_desc_hotel": "1 plate (~230g) (Temple / Restaurant Style)",
        "home_weight_g": 180,
        "hotel_weight_g": 230,
        "home_weights": {
            "cooked_rice": 128.0, "tamarind": 14.0, "peanuts": 12.0,
            "sesame_oil": 10.0, "chana_dal": 4.5, "urad_dal": 3.0,
            "jaggery": 2.0, "mustard_seeds": 1.5, "dry_red_chilli": 1.5,
            "turmeric": 0.8, "fenugreek_seeds": 0.6, "asafoetida": 0.3,
            "curry_leaves": 1.0, "salt": 0.8,
        },
        "hotel_weights": {
            "cooked_rice": 154.0, "tamarind": 18.0, "peanuts": 16.0,
            "sesame_oil": 20.0, "chana_dal": 5.5, "urad_dal": 3.5,
            "jaggery": 3.5, "mustard_seeds": 2.0, "dry_red_chilli": 2.0,
            "turmeric": 1.0, "fenugreek_seeds": 0.8, "asafoetida": 0.4,
            "curry_leaves": 1.3, "salt": 2.0,
        },
        "adjustable_keys": ["cooked_rice", "tamarind", "peanuts", "sesame_oil"],
        "nutrition": _build_full_nutrition(
            218.0, 4.4, 34.5, 6.8, 2.3, 2.6, 360.0, 175.0, 36.0, 1.9, 1.8,
            mag=38.0, zinc=0.9, phos=86.0, vita=14.0, vite=1.4, water=52.0,
            sat_ratio=0.17, mono_ratio=0.45, poly_ratio=0.38,
        ),
    },
    "Coconut rice": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Tempered Grated Coconut & Rice Toss",
        "food_state": "Cooked/Seasoned",
        "portion_desc_home": "1 bowl (~180g) (Home Style)",
        "portion_desc_hotel": "1 plate (~220g) (Restaurant / Mess Style)",
        "home_weight_g": 180,
        "hotel_weight_g": 220,
        "home_weights": {
            "cooked_rice": 120.0, "fresh_grated_coconut": 34.0, "coconut_oil": 8.0,
            "cashews": 6.0, "chana_dal": 4.0, "urad_dal": 2.5,
            "mustard_seeds": 1.2, "dry_red_chilli": 1.2, "green_chilli": 1.2,
            "curry_leaves": 0.9, "asafoetida": 0.2, "salt": 0.8,
        },
        "hotel_weights": {
            "cooked_rice": 140.0, "fresh_grated_coconut": 42.0, "coconut_oil": 14.5,
            "cashews": 9.0, "chana_dal": 5.0, "urad_dal": 3.0,
            "mustard_seeds": 1.5, "dry_red_chilli": 1.5, "green_chilli": 1.5,
            "curry_leaves": 1.0, "asafoetida": 0.3, "salt": 0.7,
        },
        "adjustable_keys": ["cooked_rice", "fresh_grated_coconut", "cashews", "coconut_oil"],
        "nutrition": _build_full_nutrition(
            234.0, 4.1, 30.8, 10.6, 2.8, 1.5, 240.0, 190.0, 28.0, 1.4, 2.0,
            mag=36.0, zinc=0.9, phos=84.0, vita=10.0, vite=0.8, water=52.0,
            sat_ratio=0.78, mono_ratio=0.14, poly_ratio=0.08,
        ),
    },
    "Bisibelebath": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "One-Pot Simmered Rice, Lentils & Spices",
        "food_state": "Cooked/Mixed",
        "portion_desc_home": "1 bowl (~220g) (Home Style)",
        "portion_desc_hotel": "1 plate (~280g) (Restaurant / Darshini Style)",
        "home_weight_g": 220,
        "hotel_weight_g": 280,
        "home_weights": {
            "raw_rice": 64.0, "toor_dal": 38.0, "mixed_vegetables": 62.0,
            "tamarind": 14.0, "bisibelebath_masala": 10.0, "ghee": 11.0,
            "cashews": 8.0, "boondi": 6.0, "mustard_seeds": 2.0,
            "curry_leaves": 2.0, "salt": 3.0,
        },
        "hotel_weights": {
            "raw_rice": 78.0, "toor_dal": 42.0, "mixed_vegetables": 68.0,
            "tamarind": 18.0, "bisibelebath_masala": 13.0, "ghee": 28.0,
            "cashews": 12.0, "boondi": 12.0, "mustard_seeds": 2.5,
            "curry_leaves": 2.5, "salt": 4.0,
        },
        "adjustable_keys": ["raw_rice", "toor_dal", "mixed_vegetables", "ghee"],
        "nutrition": _build_full_nutrition(
            188.0, 5.4, 26.8, 6.6, 3.4, 2.6, 340.0, 250.0, 42.0, 1.8, 8.5,
            chol=14.0, mag=38.0, zinc=1.0, phos=98.0, vita=48.0, vite=0.9, vitb9=42.0, water=59.0,
            sat_ratio=0.52, mono_ratio=0.33, poly_ratio=0.15,
        ),
    },
    "Kothu parotta": {
        "category": "South Indian",
        "group_category": "Full Non-Vegetarian Foods",
        "diet_type": "Eggetarian",
        "fitness_goal": "Weight Gain / Bulking Energy",
        "cooking_method": "Minced & High-Heat Tawa Stir-Fried",
        "food_state": "Cooked/Chopped",
        "portion_desc_home": "1 plate (~260g) (Home Style)",
        "portion_desc_hotel": "1 street-style plate (~320g) (Restaurant / Street Style)",
        "home_weight_g": 260,
        "hotel_weight_g": 320,
        "home_weights": {
            "parotta": 135.0, "egg": 48.0, "onion": 32.0, "tomato": 20.0,
            "salna_gravy": 10.0, "ginger_garlic_paste": 4.0, "green_chilli": 2.5,
            "curry_leaves": 1.5, "oil": 5.5, "salt": 1.5,
        },
        "hotel_weights": {
            "parotta": 155.0, "egg": 52.0, "onion": 38.0, "tomato": 22.0,
            "salna_gravy": 24.0, "ginger_garlic_paste": 5.0, "green_chilli": 3.0,
            "curry_leaves": 2.0, "oil": 17.0, "salt": 2.0,
        },
        "adjustable_keys": ["parotta", "egg", "salna_gravy", "oil"],
        "nutrition": _build_full_nutrition(
            262.0, 7.8, 31.4, 11.6, 2.2, 2.1, 460.0, 185.0, 38.0, 1.9, 5.5,
            chol=78.0, mag=24.0, zinc=1.0, phos=110.0, vita=46.0, vite=1.1, vitb12=0.35, water=45.0,
            sat_ratio=0.34, mono_ratio=0.44, poly_ratio=0.22,
        ),
    },
    "Curd vada": {
        "category": "South Indian",
        "group_category": "Breakfast & Snacks",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Fried Lentil Fritters Soaked in Tempered Curd",
        "food_state": "Soaked/Chilled",
        "portion_desc_home": "2 pieces with curd (~180g) (Home Style)",
        "portion_desc_hotel": "2 pieces with rich curd (~220g) (Restaurant / Tiffin Style)",
        "home_weight_g": 180,
        "hotel_weight_g": 220,
        "home_weights": {
            "curd": 98.0, "urad_dal": 56.0, "boondi": 6.0, "ginger": 2.5,
            "green_chilli": 2.0, "coriander": 2.5, "curry_leaves": 1.5,
            "mustard_seeds": 1.5, "oil": 8.5, "salt": 1.5,
        },
        "hotel_weights": {
            "curd": 115.0, "urad_dal": 64.0, "boondi": 12.0, "ginger": 3.0,
            "green_chilli": 2.5, "coriander": 3.0, "curry_leaves": 2.0,
            "mustard_seeds": 1.8, "oil": 14.7, "salt": 2.0,
        },
        "adjustable_keys": ["curd", "urad_dal", "oil"],
        "nutrition": _build_full_nutrition(
            178.0, 6.9, 18.2, 8.6, 2.4, 4.1, 330.0, 215.0, 108.0, 1.6, 3.0,
            chol=9.0, mag=36.0, zinc=1.0, phos=112.0, vita=32.0, vitb12=0.38, water=64.0,
            sat_ratio=0.34, mono_ratio=0.42, poly_ratio=0.24,
        ),
    },
    "Set dosa": {
        "category": "South Indian",
        "group_category": "Breakfast & Snacks",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Soft Griddle-Steamed Poha Batter",
        "food_state": "Cooked/Spongy",
        "portion_desc_home": "2 dosas (~140g) (Home Style)",
        "portion_desc_hotel": "3 dosas (~180g) (Restaurant / Darshini Style)",
        "home_weight_g": 140,
        "hotel_weight_g": 180,
        "home_weights": {
            "parboiled_rice": 82.0, "urad_dal": 30.0, "flattened_rice_poha": 18.0,
            "fenugreek_seeds": 1.5, "oil": 6.5, "salt": 2.0,
        },
        "hotel_weights": {
            "parboiled_rice": 100.0, "urad_dal": 35.0, "flattened_rice_poha": 24.0,
            "fenugreek_seeds": 2.0, "oil": 16.5, "salt": 2.5,
        },
        "adjustable_keys": ["parboiled_rice", "urad_dal", "flattened_rice_poha", "oil"],
        "nutrition": _build_full_nutrition(
            174.0, 4.5, 31.2, 3.4, 1.5, 0.9, 250.0, 145.0, 32.0, 1.7, 0.5,
            mag=30.0, zinc=0.8, phos=76.0, vita=6.0, vite=0.5, vitb9=28.0, water=57.0,
            sat_ratio=0.25, mono_ratio=0.45, poly_ratio=0.30,
        ),
    },
    "Mirchi bajji": {
        "category": "South Indian",
        "group_category": "Breakfast & Snacks",
        "diet_type": "Vegetarian",
        "fitness_goal": "High Energy / Occasional Treat",
        "cooking_method": "Batter-Coated & Deep-Fried",
        "food_state": "Cooked/Deep-fried",
        "portion_desc_home": "2 pieces (~90g) (Home Style)",
        "portion_desc_hotel": "2 large pieces (~120g) (Street / Bakery Style)",
        "home_weight_g": 90,
        "hotel_weight_g": 120,
        "home_weights": {
            "green_chilli": 34.0, "besan": 34.0, "rice_flour": 6.5,
            "oil": 12.5, "ajwain": 0.8, "turmeric": 0.5, "asafoetida": 0.3, "salt": 1.4,
        },
        "hotel_weights": {
            "green_chilli": 38.0, "besan": 42.0, "rice_flour": 10.0,
            "oil": 26.0, "ajwain": 1.0, "turmeric": 0.6, "asafoetida": 0.4, "salt": 2.0,
        },
        "adjustable_keys": ["green_chilli", "besan", "oil"],
        "nutrition": _build_full_nutrition(
            268.0, 6.4, 24.5, 16.2, 4.1, 2.2, 380.0, 290.0, 34.0, 2.1, 28.0,
            mag=42.0, zinc=0.9, phos=98.0, vita=44.0, vite=1.5, vitb9=58.0, water=48.0,
            sat_ratio=0.20, mono_ratio=0.48, poly_ratio=0.32,
        ),
    },
    "Punugulu": {
        "category": "South Indian",
        "group_category": "Breakfast & Snacks",
        "diet_type": "Vegetarian",
        "fitness_goal": "High Energy / Occasional Treat",
        "cooking_method": "Deep-Fried Fermented Batter Balls",
        "food_state": "Cooked/Deep-fried",
        "portion_desc_home": "6 pieces (~100g) (Home Style)",
        "portion_desc_hotel": "8 pieces (~130g) (Street / Tiffin Style)",
        "home_weight_g": 100,
        "hotel_weight_g": 130,
        "home_weights": {
            "dosa_batter": 66.0, "rice_flour": 8.0, "onion": 10.0,
            "green_chilli": 1.5, "cumin": 1.0, "curry_leaves": 1.0,
            "oil": 11.2, "salt": 1.3,
        },
        "hotel_weights": {
            "dosa_batter": 78.0, "rice_flour": 12.0, "onion": 12.0,
            "green_chilli": 2.0, "cumin": 1.2, "curry_leaves": 1.3,
            "oil": 21.8, "salt": 1.7,
        },
        "adjustable_keys": ["dosa_batter", "rice_flour", "oil"],
        "nutrition": _build_full_nutrition(
            264.0, 5.2, 33.4, 12.1, 1.9, 1.1, 335.0, 150.0, 28.0, 1.5, 2.0,
            mag=28.0, zinc=0.7, phos=74.0, vita=10.0, vite=1.1, vitb9=26.0, water=45.0,
            sat_ratio=0.21, mono_ratio=0.48, poly_ratio=0.31,
        ),
    },
    "Pappu": {
        "category": "South Indian",
        "group_category": "Full Vegetarian Foods",
        "diet_type": "Vegetarian",
        "fitness_goal": "Muscle Gain / Fat Loss",
        "cooking_method": "Pressure-Cooked & Ghee-Tempered Lentils",
        "food_state": "Cooked/Thick Dal",
        "portion_desc_home": "1 bowl (~150g) (Home Style)",
        "portion_desc_hotel": "1 bowl (~180g) (Restaurant / Andhra Mess Style)",
        "home_weight_g": 150,
        "hotel_weight_g": 180,
        "home_weights": {
            "toor_dal": 62.0, "tomato": 34.0, "spinach": 32.0, "tamarind": 6.0,
            "garlic": 3.5, "ghee": 5.5, "mustard_seeds": 1.5, "cumin": 1.2,
            "dry_red_chilli": 1.5, "turmeric": 0.8, "curry_leaves": 1.0, "salt": 1.0,
        },
        "hotel_weights": {
            "toor_dal": 72.0, "tomato": 38.0, "spinach": 34.0, "tamarind": 8.0,
            "garlic": 4.0, "ghee": 15.0, "mustard_seeds": 1.8, "cumin": 1.4,
            "dry_red_chilli": 2.0, "turmeric": 1.0, "curry_leaves": 1.3, "salt": 1.5,
        },
        "adjustable_keys": ["toor_dal", "tomato", "spinach", "ghee"],
        "nutrition": _build_full_nutrition(
            128.0, 6.8, 17.6, 3.4, 4.4, 2.2, 240.0, 325.0, 54.0, 2.5, 11.0,
            chol=8.0, mag=48.0, zinc=1.1, phos=118.0, vita=95.0, vite=0.8, vitb9=84.0, water=69.0,
            sat_ratio=0.50, mono_ratio=0.33, poly_ratio=0.17,
        ),
    },
    "Rava kesari": {
        "category": "South Indian",
        "group_category": "Desserts & Sweets",
        "diet_type": "Vegetarian",
        "fitness_goal": "High Energy / Occasional Treat",
        "cooking_method": "Ghee-Roasted Semolina & Sugar Syrup",
        "food_state": "Cooked/Soft Sweet",
        "portion_desc_home": "1 small bowl (~100g) (Home Style)",
        "portion_desc_hotel": "1 scoop (~120g) (Restaurant / Tiffin Style)",
        "home_weight_g": 100,
        "hotel_weight_g": 120,
        "home_weights": {
            "roasted_semolina": 28.0, "sugar": 26.0, "water": 30.0, "ghee": 10.0,
            "cashews": 3.5, "raisins": 2.0, "cardamom": 0.4, "saffron": 0.1,
        },
        "hotel_weights": {
            "roasted_semolina": 30.0, "sugar": 34.0, "water": 31.0, "ghee": 18.0,
            "cashews": 4.0, "raisins": 2.4, "cardamom": 0.5, "saffron": 0.1,
        },
        "adjustable_keys": ["roasted_semolina", "sugar", "ghee", "cashews"],
        "nutrition": _build_full_nutrition(
            322.0, 4.0, 49.5, 12.2, 1.1, 28.5, 35.0, 82.0, 18.0, 0.9, 0.0,
            chol=28.0, mag=18.0, zinc=0.5, phos=56.0, vita=84.0, vite=0.5, water=31.0,
            sat_ratio=0.58, mono_ratio=0.32, poly_ratio=0.10,
        ),
    },
    "Mysore pak": {
        "category": "South Indian",
        "group_category": "Desserts & Sweets",
        "diet_type": "Vegetarian",
        "fitness_goal": "High Energy / Calorie Surplus",
        "cooking_method": "Roasted Besan Folded in Hot Ghee & Sugar Syrup",
        "food_state": "Cooked/Dense Fudge",
        "portion_desc_home": "1 piece (~50g) (Home Style)",
        "portion_desc_hotel": "2 pieces (~80g) (Sweet Shop Style)",
        "home_weight_g": 50,
        "hotel_weight_g": 80,
        "home_weights": {
            "besan": 15.0, "sugar": 17.5, "ghee": 13.0, "water": 4.2, "cardamom": 0.3,
        },
        "hotel_weights": {
            "besan": 20.0, "sugar": 28.0, "ghee": 26.5, "water": 5.0, "cardamom": 0.5,
        },
        "adjustable_keys": ["besan", "sugar", "ghee"],
        "nutrition": _build_full_nutrition(
            476.0, 6.2, 46.8, 29.4, 2.8, 36.0, 25.0, 195.0, 24.0, 1.8, 0.0,
            chol=68.0, mag=38.0, zinc=1.0, phos=104.0, vita=195.0, vite=0.9, water=6.5,
            sat_ratio=0.60, mono_ratio=0.31, poly_ratio=0.09,
        ),
    },
    "Unniyappam": {
        "category": "South Indian",
        "group_category": "Desserts & Sweets",
        "diet_type": "Vegetarian",
        "fitness_goal": "High Energy / Occasional Treat",
        "cooking_method": "Pan-Fried in Ghee-Coconut Oil",
        "food_state": "Cooked/Caramelized Fritter",
        "portion_desc_home": "3 pieces (~90g) (Home Style)",
        "portion_desc_hotel": "4 pieces (~120g) (Temple / Bakery Style)",
        "home_weight_g": 90,
        "hotel_weight_g": 120,
        "home_weights": {
            "raw_rice": 32.0, "banana": 20.0, "jaggery": 19.0,
            "fresh_grated_coconut": 8.0, "ghee": 4.5, "coconut_oil": 4.5,
            "sesame_seeds": 1.2, "cardamom": 0.8,
        },
        "hotel_weights": {
            "raw_rice": 40.0, "banana": 24.0, "jaggery": 26.0,
            "fresh_grated_coconut": 10.0, "ghee": 8.0, "coconut_oil": 9.5,
            "sesame_seeds": 1.5, "cardamom": 1.0,
        },
        "adjustable_keys": ["raw_rice", "banana", "jaggery", "coconut_oil"],
        "nutrition": _build_full_nutrition(
            306.0, 3.4, 48.2, 11.4, 2.2, 22.0, 45.0, 210.0, 32.0, 1.9, 2.5,
            chol=12.0, mag=34.0, zinc=0.6, phos=68.0, vita=22.0, vite=0.6, water=33.0,
            sat_ratio=0.72, mono_ratio=0.20, poly_ratio=0.08,
        ),
    },
    "Kozhukattai": {
        "category": "South Indian",
        "group_category": "Desserts & Sweets",
        "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness",
        "cooking_method": "Steamed Rice-Flour Dumplings",
        "food_state": "Cooked/Steamed",
        "portion_desc_home": "2 dumplings (~100g) (Home Style)",
        "portion_desc_hotel": "3 dumplings (~135g) (Festive / Restaurant Style)",
        "home_weight_g": 100,
        "hotel_weight_g": 135,
        "home_weights": {
            "rice_flour": 42.0, "fresh_grated_coconut": 24.0, "jaggery": 19.0,
            "water": 12.0, "ghee": 2.0, "cardamom": 0.6, "salt": 0.4,
        },
        "hotel_weights": {
            "rice_flour": 54.0, "fresh_grated_coconut": 33.0, "jaggery": 28.0,
            "water": 15.0, "ghee": 3.8, "cardamom": 0.7, "salt": 0.5,
        },
        "adjustable_keys": ["rice_flour", "fresh_grated_coconut", "jaggery"],
        "nutrition": _build_full_nutrition(
            242.0, 3.2, 43.0, 6.8, 2.6, 16.5, 110.0, 145.0, 28.0, 1.5, 0.5,
            chol=5.0, mag=24.0, zinc=0.5, phos=58.0, vita=8.0, vite=0.4, water=43.0,
            sat_ratio=0.76, mono_ratio=0.16, poly_ratio=0.08,
        ),
    },
}


def _verify_canonical_list():
    assert len(CANONICAL_233_NAMES) == 233, f"Expected 233 classes, got {len(CANONICAL_233_NAMES)}"
    assert len({n.lower() for n in CANONICAL_233_NAMES}) == 233, "Case-insensitive collision in CANONICAL_233_NAMES!"
    if os.path.exists(FD_V5_YAML):
        with open(FD_V5_YAML, "r", encoding="utf-8") as f:
            v5_cfg = yaml.safe_load(f)
        v5_names = [v5_cfg["names"][i] for i in range(203)]
        assert CANONICAL_233_NAMES[:203] == v5_names, "0..202 mismatch against Food Detection V5!"
    if os.path.exists(FD_V6_YAML):
        with open(FD_V6_YAML, "r", encoding="utf-8") as f:
            v6_cfg = yaml.safe_load(f)
        v6_names = [v6_cfg["names"][i] for i in range(233)]
        assert CANONICAL_233_NAMES == v6_names, "0..232 mismatch against Food Detection V6!"


def _build_master_row_from_new(fid: int, name: str, info: dict) -> dict:
    nut = info["nutrition"]
    ings = list(info["home_weights"].keys())
    row = {
        "food_id": fid,
        "food_name": name,
        "category": info["category"],
        "group_category": info["group_category"],
        "diet_type": info["diet_type"],
        "fitness_goal": info["fitness_goal"],
        **{k: nut[k] for k in FULL_NUT_KEYS},
        "ingredients": ", ".join(ings),
    }
    return row


def _build_split_rows_from_new(fid: int, name: str, info: dict) -> dict:
    nut = info["nutrition"]
    ings = list(info["home_weights"].keys())
    toks = ";".join(ings)
    disp = ", ".join(t.replace("_", " ").title() for t in ings)
    rows = {}
    configs = [
        ("hotel_style", 1.15, 0.98, 1.25, 1.05, 1.12),
        ("home_style", 0.95, 1.02, 0.85, 0.98, 0.92),
        ("healthy_choice", 0.86, 1.08, 0.72, 0.92, 0.78),
        ("standard", 1.00, 1.00, 1.00, 1.00, 1.00),
    ]
    for rtype, cal_m, prot_m, fat_m, carb_m, sod_m in configs:
        rows[rtype] = {
            "food_id": fid,
            "food_name": name,
            "category": info["category"],
            "recipe_type": rtype,
            "ingredients_tokens": toks,
            "ingredients_display": disp,
            "calories_kcal": round(nut["calories_kcal"] * cal_m, 1),
            "protein_g": round(nut["protein_g"] * prot_m, 1),
            "carbohydrates_g": round(nut["carbohydrates_g"] * carb_m, 1),
            "fat_g": round(nut["fat_g"] * fat_m, 1),
            "fiber_g": round(nut["fiber_g"], 1),
            "sugar_g": round(nut["sugar_g"], 1),
            "sodium_mg": round(nut["sodium_mg"] * sod_m, 1),
            "potassium_mg": round(nut["potassium_mg"], 1),
            "calcium_mg": round(nut["calcium_mg"], 1),
            "iron_mg": round(nut["iron_mg"], 1),
            "vitamin_c_mg": round(nut["vitamin_c_mg"], 1),
        }
    return rows


def _make_style_nutrition(base_nut: dict, split_row: dict, weight_g: float) -> dict:
    scale = weight_g / 100.0
    out = dict(base_nut)
    for k in NUT_TARGETS:
        if k in split_row:
            out[k] = round(float(split_row[k]) * scale, 1)
    out["net_carbs_g"] = round(max(0.0, out["carbohydrates_g"] - out["fiber_g"]), 1)
    fat = out["fat_g"]
    out["saturated_fat_g"] = round(fat * 0.30, 2)
    out["monounsaturated_fat_g"] = round(fat * 0.45, 2)
    out["polyunsaturated_fat_g"] = round(fat * 0.25, 2)
    return out


def build_v6():
    _verify_canonical_list()
    os.makedirs(V6_DIR, exist_ok=True)

    name_to_v6_id = {name: idx for idx, name in enumerate(CANONICAL_233_NAMES)}
    new_names_set = set(NEW_V6_FOODS.keys())
    existing_names_set = set(CANONICAL_233_NAMES[:203])

    # Load read-only V4 files
    master_v4 = pd.read_csv(os.path.join(V4_DIR, "food_and_nutrition_master_v4.csv"))
    tr_v4 = pd.read_csv(os.path.join(V4_DIR, "train.csv"))
    va_v4 = pd.read_csv(os.path.join(V4_DIR, "val.csv"))
    te_v4 = pd.read_csv(os.path.join(V4_DIR, "test.csv"))
    all_splits_v4 = pd.concat([tr_v4, va_v4, te_v4], ignore_index=True)

    with open(os.path.join(V4_DIR, "dishes_ingredients_map_v4.json"), "r", encoding="utf-8") as f:
        d_map_v4 = json.load(f)
    with open(os.path.join(V4_DIR, "home_hotel_recipes_v4.json"), "r", encoding="utf-8") as f:
        hh_v4 = json.load(f)

    # Filter out the 16 non-YOLO gym foods; preserve 0..202 from V4, and build 203..232 (incl. re-indexed Pesarattu=219)
    master_existing = master_v4[master_v4["food_name"].isin(existing_names_set)].copy()
    master_existing["food_id"] = master_existing["food_name"].map(name_to_v6_id)

    splits_existing = all_splits_v4[all_splits_v4["food_name"].isin(existing_names_set)].copy()
    splits_existing["food_id"] = splits_existing["food_name"].map(name_to_v6_id)

    new_master_rows = []
    new_train_rows = []
    new_val_rows = []
    new_test_rows = []
    new_split_lookup = {}

    for fid in range(203, 233):
        name = CANONICAL_233_NAMES[fid]
        info = NEW_V6_FOODS[name]
        new_master_rows.append(_build_master_row_from_new(fid, name, info))
        srows = _build_split_rows_from_new(fid, name, info)
        new_split_lookup[name] = srows
        new_train_rows.extend([srows["home_style"], srows["hotel_style"]])
        new_val_rows.append(srows["healthy_choice"])
        new_test_rows.append(srows["standard"])

    master_v6 = pd.concat([master_existing, pd.DataFrame(new_master_rows)], ignore_index=True)
    master_v6 = master_v6[MASTER_COLS].sort_values("food_id").reset_index(drop=True)

    train_v6 = pd.concat(
        [splits_existing[splits_existing["recipe_type"].isin(["home_style", "hotel_style"])], pd.DataFrame(new_train_rows)],
        ignore_index=True,
    )[SPLIT_COLS].sort_values(["food_id", "recipe_type"]).reset_index(drop=True)

    val_v6 = pd.concat(
        [splits_existing[splits_existing["recipe_type"] == "healthy_choice"], pd.DataFrame(new_val_rows)],
        ignore_index=True,
    )[SPLIT_COLS].sort_values(["food_id", "recipe_type"]).reset_index(drop=True)

    test_v6 = pd.concat(
        [splits_existing[splits_existing["recipe_type"] == "standard"], pd.DataFrame(new_test_rows)],
        ignore_index=True,
    )[SPLIT_COLS].sort_values(["food_id", "recipe_type"]).reset_index(drop=True)

    assert len(master_v6) == 233, f"Expected 233 master rows, got {len(master_v6)}"
    assert len(train_v6) == 466, f"Expected 466 train rows, got {len(train_v6)}"
    assert len(val_v6) == 233, f"Expected 233 val rows, got {len(val_v6)}"
    assert len(test_v6) == 233, f"Expected 233 test rows, got {len(test_v6)}"

    # Build dishes_ingredients_map_v6.json and home_hotel_recipes_v6.json in exact 0..232 order
    master_by_name = {r["food_name"]: r for _, r in master_v6.iterrows()}
    d_map_v6 = {}
    hh_v6 = {}

    for fid, name in enumerate(CANONICAL_233_NAMES):
        mrow = master_by_name[name]
        full_nut = {k: float(mrow[k]) for k in FULL_NUT_KEYS}

        if name in new_names_set:
            info = NEW_V6_FOODS[name]
            ings_list = list(info["home_weights"].keys())
            disp = ", ".join(t.replace("_", " ").title() for t in ings_list)
            d_map_v6[name] = {
                "food_id": fid,
                "food_name": name,
                "category": info["category"],
                "group_category": info["group_category"],
                "diet_type": info["diet_type"],
                "fitness_goal": info["fitness_goal"],
                "portion_size": f"1 serving (~{info['home_weight_g']}g)",
                "nutrition": full_nut,
                "nutrition_per_100g": dict(full_nut),
                "main_ingredients": list(ings_list),
                "ingredients": list(ings_list),
                "ingredient_display": disp,
                "cooking_method": info["cooking_method"],
                "food_state": info["food_state"],
            }
            home_ings = _normalize_weights(info["home_weights"], info["home_weight_g"])
            hotel_ings = _normalize_weights(info["hotel_weights"], info["hotel_weight_g"])
            srows = new_split_lookup[name]
            hh_v6[name] = {
                "food_id": fid,
                "food_name": name,
                "category": info["category"],
                "home": {
                    "portion_desc": info["portion_desc_home"],
                    "total_weight_g": info["home_weight_g"],
                    "ingredients": home_ings,
                    "nutrition": _make_style_nutrition(full_nut, srows["home_style"], info["home_weight_g"]),
                    "note": "Prepared at home with controlled oil/salt and traditional South Indian tempering.",
                },
                "hotel": {
                    "portion_desc": info["portion_desc_hotel"],
                    "total_weight_g": info["hotel_weight_g"],
                    "ingredients": hotel_ings,
                    "nutrition": _make_style_nutrition(full_nut, srows["hotel_style"], info["hotel_weight_g"]),
                    "note": "Restaurant / Sadya style typically includes higher oil/ghee, richer tempering, and larger serving weight.",
                },
                "adjustable_keys": list(info["adjustable_keys"]),
            }
        else:
            # Existing V4 entry (0..202): normalize so BOTH main_ingredients & ingredients and all fields exist
            v4_d = dict(d_map_v4[name])
            ings_list = list(v4_d.get("main_ingredients") or v4_d.get("ingredients") or [])
            if not ings_list:
                ings_list = [t.strip() for t in str(mrow["ingredients"]).split(",") if t.strip()]
            disp = v4_d.get("ingredient_display") or ", ".join(t.replace("_", " ").title() for t in ings_list)
            nut_std = dict(v4_d.get("nutrition") or full_nut)
            # Fill any missing keys from master row
            for k in FULL_NUT_KEYS:
                if k not in nut_std:
                    nut_std[k] = full_nut[k]
            nut_100 = dict(v4_d.get("nutrition_per_100g") or nut_std)
            for k in FULL_NUT_KEYS:
                if k not in nut_100:
                    nut_100[k] = full_nut[k]

            d_map_v6[name] = {
                "food_id": fid,
                "food_name": name,
                "category": v4_d.get("category", mrow["category"]),
                "group_category": v4_d.get("group_category", mrow["group_category"]),
                "diet_type": v4_d.get("diet_type", mrow["diet_type"]),
                "fitness_goal": v4_d.get("fitness_goal", mrow["fitness_goal"]),
                "portion_size": v4_d.get("portion_size", "1 serving (~100g)"),
                "nutrition": nut_std,
                "nutrition_per_100g": nut_100,
                "main_ingredients": list(ings_list),
                "ingredients": list(ings_list),
                "ingredient_display": disp,
                "cooking_method": v4_d.get("cooking_method", "Standard Preparation"),
                "food_state": v4_d.get("food_state", "Prepared / Ready to Serve"),
            }

            v4_hh = dict(hh_v4[name])
            home_block = dict(v4_hh["home"])
            hotel_block = dict(v4_hh["hotel"])
            home_block.setdefault("note", "Prepared at home with controlled oil/sugar and natural ingredients.")
            hotel_block.setdefault("note", "Restaurant preparation typically includes higher oil, butter, or seasoning.")
            for k in FULL_NUT_KEYS:
                home_block["nutrition"].setdefault(k, full_nut[k])
                hotel_block["nutrition"].setdefault(k, full_nut[k])
            adj = list(v4_hh.get("adjustable_keys") or list(home_block.get("ingredients", {}).keys())[:4])

            hh_v6[name] = {
                "food_id": fid,
                "food_name": name,
                "category": v4_hh.get("category", mrow["category"]),
                "home": home_block,
                "hotel": hotel_block,
                "adjustable_keys": adj,
            }

    # Build ingredients_vocabulary_v6.csv cleanly from all tokens in train/val/test
    all_tokens = set()
    for df in (train_v6, val_v6, test_v6):
        for s in df["ingredients_tokens"].dropna():
            for t in str(s).split(";"):
                tc = t.strip().lower()
                if tc:
                    all_tokens.add(tc)
    sorted_tokens = sorted(all_tokens)
    vocab_v6 = pd.DataFrame([
        {
            "ingredient_id": idx,
            "ingredient_key": tok,
            "display_name": tok.replace("_", " ").title(),
        }
        for idx, tok in enumerate(sorted_tokens)
    ])

    # Write all 8 V6 output files
    master_v6.to_csv(os.path.join(V6_DIR, "food_and_nutrition_master_v6.csv"), index=False)
    train_v6.to_csv(os.path.join(V6_DIR, "train.csv"), index=False)
    val_v6.to_csv(os.path.join(V6_DIR, "val.csv"), index=False)
    test_v6.to_csv(os.path.join(V6_DIR, "test.csv"), index=False)
    vocab_v6.to_csv(os.path.join(V6_DIR, "ingredients_vocabulary_v6.csv"), index=False)

    with open(os.path.join(V6_DIR, "dishes_ingredients_map_v6.json"), "w", encoding="utf-8") as f:
        json.dump(d_map_v6, f, indent=2)
    with open(os.path.join(V6_DIR, "home_hotel_recipes_v6.json"), "w", encoding="utf-8") as f:
        json.dump(hh_v6, f, indent=2)

    v6_yaml = {
        "version": 6.0,
        "description": "Ingredient Identification & Comprehensive Nutrition Dataset Version 6 (233 Classes Aligned 1-to-1 with YOLO V6)",
        "num_foods": len(master_v6),
        "num_ingredients": len(vocab_v6),
        "total_samples": len(train_v6) + len(val_v6) + len(test_v6),
        "train_samples": len(train_v6),
        "val_samples": len(val_v6),
        "test_samples": len(test_v6),
        "nutrition_targets": NUT_TARGETS,
        "names": {int(r["food_id"]): r["food_name"] for _, r in master_v6.iterrows()},
        "ingredients": {int(r["ingredient_id"]): r["display_name"] for _, r in vocab_v6.iterrows()},
    }
    with open(os.path.join(V6_DIR, "dataset.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(v6_yaml, f, sort_keys=False, allow_unicode=True)

    print(f"Built Version 6 Ingredient Dataset at: {V6_DIR}")
    print(f"  num_foods={len(master_v6)}, num_ingredients={len(vocab_v6)}")
    print(f"  train={len(train_v6)}, val={len(val_v6)}, test={len(test_v6)}, total={len(train_v6) + len(val_v6) + len(test_v6)}")


if __name__ == "__main__":
    build_v6()
