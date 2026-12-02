"""
Ingredient Identification Version 4 - 198-Class Dataset Builder
Reads from Version3 Used Data (read-only) and Food_Detection/DataSet/Version4 Used Data/dataset.yaml
to build Incredient_Identification/DataSet/Version4 Used Data aligned 1-to-1 with Food Detection V4.
"""

import os
import json
import yaml
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ING_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(ING_ROOT, ".."))

V3_DIR = os.path.join(ING_ROOT, "DataSet", "Version3 Used Data")
V4_DIR = os.path.join(ING_ROOT, "DataSet", "Version4 Used Data")
FD_V4_YAML = os.path.join(REPO_ROOT, "Food_Detection", "DataSet", "Version4 Used Data", "dataset.yaml")

NUT_COLS = [
    "calories_kcal", "protein_g", "carbohydrates_g", "fat_g", "fiber_g",
    "sugar_g", "sodium_mg", "potassium_mg", "calcium_mg", "iron_mg", "vitamin_c_mg"
]

NEW_V4_FOODS = {
    "Appalam": {
        "category": "South Indian", "group_category": "Full Vegetarian Foods", "diet_type": "Vegetarian",
        "fitness_goal": "Light Snack / Side", "ingredients": ["urad_dal", "rice_flour", "asafoetida", "oil", "salt"],
        "calories_kcal": 371.0, "protein_g": 18.5, "carbohydrates_g": 45.0, "fat_g": 12.5, "fiber_g": 6.0,
        "sugar_g": 1.2, "sodium_mg": 850.0, "potassium_mg": 420.0, "calcium_mg": 70.0, "iron_mg": 3.5, "vitamin_c_mg": 0.0,
    },
    "Beetroot poriyal": {
        "category": "South Indian", "group_category": "Full Vegetarian Foods", "diet_type": "Vegetarian",
        "fitness_goal": "Weight Loss / Fat Loss", "ingredients": ["beetroot", "fresh_grated_coconut", "mustard_seeds", "urad_dal", "curry_leaves", "green_chilli", "oil", "salt"],
        "calories_kcal": 88.0, "protein_g": 2.4, "carbohydrates_g": 12.5, "fat_g": 3.4, "fiber_g": 3.5,
        "sugar_g": 6.5, "sodium_mg": 240.0, "potassium_mg": 310.0, "calcium_mg": 26.0, "iron_mg": 1.1, "vitamin_c_mg": 6.5,
    },
    "Carrot poriyal": {
        "category": "South Indian", "group_category": "Full Vegetarian Foods", "diet_type": "Vegetarian",
        "fitness_goal": "Weight Loss / Fat Loss", "ingredients": ["carrot", "fresh_grated_coconut", "mustard_seeds", "urad_dal", "curry_leaves", "green_chilli", "oil", "salt"],
        "calories_kcal": 85.0, "protein_g": 1.9, "carbohydrates_g": 11.8, "fat_g": 3.5, "fiber_g": 3.4,
        "sugar_g": 4.8, "sodium_mg": 230.0, "potassium_mg": 295.0, "calcium_mg": 34.0, "iron_mg": 0.7, "vitamin_c_mg": 5.5,
    },
    "Beans poriyal": {
        "category": "South Indian", "group_category": "Full Vegetarian Foods", "diet_type": "Vegetarian",
        "fitness_goal": "Weight Loss / Fat Loss", "ingredients": ["beans", "fresh_grated_coconut", "mustard_seeds", "urad_dal", "curry_leaves", "green_chilli", "oil", "salt"],
        "calories_kcal": 82.0, "protein_g": 2.8, "carbohydrates_g": 9.5, "fat_g": 3.6, "fiber_g": 3.8,
        "sugar_g": 2.1, "sodium_mg": 220.0, "potassium_mg": 245.0, "calcium_mg": 42.0, "iron_mg": 1.2, "vitamin_c_mg": 11.0,
    },
    "Cabbage poriyal": {
        "category": "South Indian", "group_category": "Full Vegetarian Foods", "diet_type": "Vegetarian",
        "fitness_goal": "Weight Loss / Fat Loss", "ingredients": ["cabbage", "fresh_grated_coconut", "mustard_seeds", "urad_dal", "curry_leaves", "green_chilli", "turmeric", "oil", "salt"],
        "calories_kcal": 76.0, "protein_g": 2.1, "carbohydrates_g": 8.4, "fat_g": 3.8, "fiber_g": 2.9,
        "sugar_g": 3.1, "sodium_mg": 215.0, "potassium_mg": 210.0, "calcium_mg": 40.0, "iron_mg": 0.8, "vitamin_c_mg": 24.0,
    },
    "Coconut chutney": {
        "category": "South Indian", "group_category": "Full Vegetarian Foods", "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness", "ingredients": ["fresh_grated_coconut", "chana_dal", "green_chilli", "ginger", "curry_leaves", "mustard_seeds", "oil", "salt"],
        "calories_kcal": 195.0, "protein_g": 4.0, "carbohydrates_g": 9.5, "fat_g": 16.0, "fiber_g": 4.8,
        "sugar_g": 2.2, "sodium_mg": 310.0, "potassium_mg": 215.0, "calcium_mg": 24.0, "iron_mg": 1.3, "vitamin_c_mg": 3.0,
    },
    "Tomato chutney": {
        "category": "South Indian", "group_category": "Full Vegetarian Foods", "diet_type": "Vegetarian",
        "fitness_goal": "Balanced Diet / Daily Fitness", "ingredients": ["tomato", "onion", "dry_red_chilli", "garlic", "urad_dal", "mustard_seeds", "curry_leaves", "oil", "salt"],
        "calories_kcal": 112.0, "protein_g": 2.4, "carbohydrates_g": 11.5, "fat_g": 6.4, "fiber_g": 2.3,
        "sugar_g": 4.8, "sodium_mg": 360.0, "potassium_mg": 265.0, "calcium_mg": 22.0, "iron_mg": 1.0, "vitamin_c_mg": 16.0,
    },
    "Mint chutney": {
        "category": "South Indian", "group_category": "Full Vegetarian Foods", "diet_type": "Vegetarian",
        "fitness_goal": "Weight Loss / Fat Loss", "ingredients": ["mint", "coriander", "green_chilli", "ginger", "lemon_juice", "cumin", "salt"],
        "calories_kcal": 62.0, "protein_g": 2.6, "carbohydrates_g": 9.2, "fat_g": 1.4, "fiber_g": 4.2,
        "sugar_g": 1.5, "sodium_mg": 290.0, "potassium_mg": 340.0, "calcium_mg": 85.0, "iron_mg": 3.2, "vitamin_c_mg": 22.0,
    },
}


def build_v4():
    os.makedirs(V4_DIR, exist_ok=True)
    with open(FD_V4_YAML, "r", encoding="utf-8") as f:
        fd_cfg = yaml.safe_load(f)
    v4_names = fd_cfg["names"]
    name_to_v4_id = {v4_names[i]: i for i in range(len(v4_names))}

    master_v3 = pd.read_csv(os.path.join(V3_DIR, "food_and_nutrition_master_v3.csv"))
    master_v4 = master_v3[master_v3["food_name"].isin(name_to_v4_id)].copy()
    master_v4["food_id"] = master_v4["food_name"].map(name_to_v4_id)

    train_v3 = pd.read_csv(os.path.join(V3_DIR, "train.csv"))
    val_v3 = pd.read_csv(os.path.join(V3_DIR, "val.csv"))
    test_v3 = pd.read_csv(os.path.join(V3_DIR, "test.csv"))

    def remap_split(df):
        sub = df[df["food_name"].isin(name_to_v4_id)].copy()
        sub["food_id"] = sub["food_name"].map(name_to_v4_id)
        return sub

    train_v4 = remap_split(train_v3)
    val_v4 = remap_split(val_v3)
    test_v4 = remap_split(test_v3)

    with open(os.path.join(V3_DIR, "dishes_ingredients_map_v3.json"), "r", encoding="utf-8") as f:
        d_map_v3 = json.load(f)
    with open(os.path.join(V3_DIR, "home_hotel_recipes_v3.json"), "r", encoding="utf-8") as f:
        hh_v3 = json.load(f)

    d_map_v4 = {}
    hh_v4 = {}
    for v4_id, name in v4_names.items():
        if name in d_map_v3:
            entry = dict(d_map_v3[name])
            entry["food_id"] = int(v4_id)
            d_map_v4[name] = entry
        if name in hh_v3:
            entry = dict(hh_v3[name])
            entry["food_id"] = int(v4_id)
            hh_v4[name] = entry

    # Append NEW_V4_FOODS (Appalam, Poriyal types, Chutney types)
    new_master_rows, new_tr, new_va, new_te = [], [], [], []
    for name, info in NEW_V4_FOODS.items():
        if name not in name_to_v4_id:
            continue
        fid = int(name_to_v4_id[name])
        if name not in set(master_v4["food_name"]):
            fat = info["fat_g"]
            new_master_rows.append({
                "food_id": fid, "food_name": name, "category": info["category"],
                "group_category": info["group_category"], "diet_type": info["diet_type"],
                "fitness_goal": info["fitness_goal"], "calories_kcal": info["calories_kcal"],
                "protein_g": info["protein_g"], "carbohydrates_g": info["carbohydrates_g"],
                "fat_g": fat, "fiber_g": info["fiber_g"], "sugar_g": info["sugar_g"],
                "net_carbs_g": round(max(0.0, info["carbohydrates_g"] - info["fiber_g"]), 1),
                "saturated_fat_g": round(fat * 0.30, 2), "monounsaturated_fat_g": round(fat * 0.45, 2),
                "polyunsaturated_fat_g": round(fat * 0.25, 2), "trans_fat_g": 0.0, "cholesterol_mg": 0.0,
                "sodium_mg": info["sodium_mg"], "potassium_mg": info["potassium_mg"],
                "calcium_mg": info["calcium_mg"], "iron_mg": info["iron_mg"],
                "magnesium_mg": 26.0, "zinc_mg": 0.7, "phosphorus_mg": 60.0,
                "vitamin_a_mcg": 14.0, "vitamin_c_mg": info["vitamin_c_mg"], "vitamin_d_mcg": 0.0,
                "vitamin_e_mg": 0.6, "vitamin_b1_thiamine_mg": 0.11, "vitamin_b6_mg": 0.10,
                "vitamin_b9_folate_mcg": 24.0, "vitamin_b12_mcg": 0.0, "water_moisture_g": 48.0,
                "ingredients": ", ".join(info["ingredients"]),
            })
            toks = ";".join(info["ingredients"])
            disp = ", ".join(t.replace("_", " ").title() for t in info["ingredients"])
            for target_list, rtype, cm, pm, fm in [
                (new_tr, "hotel_style", 1.15, 0.98, 1.25),
                (new_tr, "home_style", 0.95, 1.02, 0.85),
                (new_va, "healthy_choice", 0.85, 1.10, 0.70),
                (new_te, "standard", 1.00, 1.00, 1.00),
            ]:
                target_list.append({
                    "food_id": fid, "food_name": name, "category": info["category"], "recipe_type": rtype,
                    "ingredients_tokens": toks, "ingredients_display": disp,
                    "calories_kcal": round(info["calories_kcal"] * cm, 1),
                    "protein_g": round(info["protein_g"] * pm, 1),
                    "carbohydrates_g": round(info["carbohydrates_g"], 1),
                    "fat_g": round(info["fat_g"] * fm, 1),
                    "fiber_g": info["fiber_g"], "sugar_g": info["sugar_g"],
                    "sodium_mg": info["sodium_mg"], "potassium_mg": info["potassium_mg"],
                    "calcium_mg": info["calcium_mg"], "iron_mg": info["iron_mg"], "vitamin_c_mg": info["vitamin_c_mg"],
                })
        ing_dict = {t: round(100.0 / len(info["ingredients"]), 1) for t in info["ingredients"]}
        nut_std = {c: info[c] for c in NUT_COLS}
        d_map_v4[name] = {
            "food_id": fid, "food_name": name, "category": info["category"],
            "group_category": info["group_category"], "diet_type": info["diet_type"],
            "fitness_goal": info["fitness_goal"], "portion_size": "1 serving (~100g)",
            "nutrition": nut_std, "ingredients": info["ingredients"],
        }
        hh_v4[name] = {
            "food_id": fid, "food_name": name, "category": info["category"],
            "home": {"portion_desc": "1 serving (~100g) (Home Style)", "total_weight_g": 100, "ingredients": ing_dict, "nutrition": nut_std},
            "hotel": {"portion_desc": "1 serving (~100g) (Hotel Style)", "total_weight_g": 100, "ingredients": ing_dict, "nutrition": nut_std},
        }

    if new_master_rows:
        master_v4 = pd.concat([master_v4, pd.DataFrame(new_master_rows)], ignore_index=True)
        train_v4 = pd.concat([train_v4, pd.DataFrame(new_tr)], ignore_index=True)
        val_v4 = pd.concat([val_v4, pd.DataFrame(new_va)], ignore_index=True)
        test_v4 = pd.concat([test_v4, pd.DataFrame(new_te)], ignore_index=True)

    master_v4 = master_v4.sort_values("food_id").reset_index(drop=True)
    train_v4 = train_v4.sort_values(["food_id", "recipe_type"]).reset_index(drop=True)
    val_v4 = val_v4.sort_values(["food_id", "recipe_type"]).reset_index(drop=True)
    test_v4 = test_v4.sort_values(["food_id", "recipe_type"]).reset_index(drop=True)
    assert len(master_v4) == len(v4_names), f"Mismatch: {len(master_v4)} vs {len(v4_names)}"

    # Rebuild vocabulary cleanly from V4 splits
    all_tokens = set()
    for df in (train_v4, val_v4, test_v4):
        for s in df["ingredients_tokens"].dropna():
            for t in str(s).split(";"):
                tc = t.strip().lower()
                if tc:
                    all_tokens.add(tc)
    sorted_tokens = sorted(all_tokens)
    vocab_v4 = pd.DataFrame([
        {"ingredient_id": idx, "ingredient_key": tok, "display_name": tok.replace("_", " ").title()}
        for idx, tok in enumerate(sorted_tokens)
    ])

    master_v4.to_csv(os.path.join(V4_DIR, "food_and_nutrition_master_v4.csv"), index=False)
    train_v4.to_csv(os.path.join(V4_DIR, "train.csv"), index=False)
    val_v4.to_csv(os.path.join(V4_DIR, "val.csv"), index=False)
    test_v4.to_csv(os.path.join(V4_DIR, "test.csv"), index=False)
    vocab_v4.to_csv(os.path.join(V4_DIR, "ingredients_vocabulary_v4.csv"), index=False)

    with open(os.path.join(V4_DIR, "dishes_ingredients_map_v4.json"), "w", encoding="utf-8") as f:
        json.dump(d_map_v4, f, indent=2)
    with open(os.path.join(V4_DIR, "home_hotel_recipes_v4.json"), "w", encoding="utf-8") as f:
        json.dump(hh_v4, f, indent=2)

    v4_yaml = {
        "version": 4.0,
        "description": "Ingredient Identification & Comprehensive Nutrition Dataset Version 4 (198 Visually-Distinct Classes)",
        "num_foods": len(master_v4),
        "num_ingredients": len(vocab_v4),
        "total_samples": len(train_v4) + len(val_v4) + len(test_v4),
        "train_samples": len(train_v4),
        "val_samples": len(val_v4),
        "test_samples": len(test_v4),
        "nutrition_targets": NUT_COLS,
        "names": {int(r["food_id"]): r["food_name"] for _, r in master_v4.iterrows()},
        "ingredients": {int(r["ingredient_id"]): r["display_name"] for _, r in vocab_v4.iterrows()},
    }
    with open(os.path.join(V4_DIR, "dataset.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(v4_yaml, f, sort_keys=False, allow_unicode=True)

    print(f"Built Version 4 Ingredient Dataset at: {V4_DIR}")
    print(f"  num_foods={len(master_v4)}, num_ingredients={len(vocab_v4)}")
    print(f"  train={len(train_v4)}, val={len(val_v4)}, test={len(test_v4)}")


if __name__ == "__main__":
    build_v4()

