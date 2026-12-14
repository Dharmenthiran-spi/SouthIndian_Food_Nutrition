"""
Ingredient Identification & Nutrition Version 7 — 258-Class Dataset Builder
Reads Incredient_Identification/DataSet/Version6 Used Data (233 classes, read-only),
appends the 25 new Chinese & Indo-Chinese dishes (233..257),
and writes all 8 aligned V7 files into Incredient_Identification/DataSet/Version7 Used Data/.
"""

import json
import os
import pandas as pd
import yaml

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ING_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
REPO_ROOT = os.path.abspath(os.path.join(ING_ROOT, ".."))

V6_DIR = os.path.join(ING_ROOT, "DataSet", "Version6 Used Data")
V7_DIR = os.path.join(ING_ROOT, "DataSet", "Version7 Used Data")

NUT_TARGETS = [
    "calories_kcal", "protein_g", "carbohydrates_g", "fat_g", "fiber_g",
    "sugar_g", "sodium_mg", "potassium_mg", "calcium_mg", "iron_mg", "vitamin_c_mg",
]

CHINESE_RECIPES = {
    "Gobi manchurian": ("Indo-Chinese", "Vegetarian", "Dry Stir-Fry / Gravy", 175, 210, 195, 4.2, 24.0, 9.0, 2.6, 5.2, 580, 245, 32, 1.3, 28.0,
        {"cauliflower": 100, "cornflour": 22, "soy_sauce": 10, "garlic": 8, "spring_onion": 10, "cooking_oil": 15, "chilli_sauce": 10},
        {"cauliflower": 115, "cornflour": 28, "soy_sauce": 14, "garlic": 10, "spring_onion": 12, "cooking_oil": 21, "chilli_sauce": 10}),
    "Veg manchurian": ("Indo-Chinese", "Vegetarian", "Fried Balls in Gravy", 180, 220, 185, 4.5, 22.0, 8.5, 3.0, 4.8, 620, 230, 34, 1.4, 16.0,
        {"cabbage": 55, "carrot": 35, "cornflour": 25, "soy_sauce": 12, "garlic": 8, "spring_onion": 10, "cooking_oil": 18, "chilli_sauce": 17},
        {"cabbage": 65, "carrot": 40, "cornflour": 32, "soy_sauce": 16, "garlic": 10, "spring_onion": 12, "cooking_oil": 25, "chilli_sauce": 20}),
    "Chicken manchurian": ("Indo-Chinese", "Non-Vegetarian", "Stir-Fry / Gravy", 180, 220, 215, 16.5, 13.0, 10.5, 1.2, 4.0, 640, 260, 22, 1.5, 10.0,
        {"chicken": 105, "cornflour": 18, "soy_sauce": 12, "garlic": 8, "capsicum": 15, "cooking_oil": 14, "spring_onion": 8},
        {"chicken": 125, "cornflour": 22, "soy_sauce": 16, "garlic": 10, "capsicum": 18, "cooking_oil": 20, "spring_onion": 9}),
    "Chilli chicken": ("Indo-Chinese", "Non-Vegetarian", "Wok Stir-Fry", 170, 210, 225, 18.0, 11.5, 11.8, 1.4, 3.8, 680, 275, 20, 1.6, 22.0,
        {"chicken": 105, "capsicum": 22, "onion": 18, "soy_sauce": 10, "chilli_sauce": 12, "garlic": 6, "cooking_oil": 14},
        {"chicken": 125, "capsicum": 24, "onion": 20, "soy_sauce": 13, "chilli_sauce": 15, "garlic": 8, "cooking_oil": 19}),
    "Chilli paneer": ("Indo-Chinese", "Vegetarian", "Wok Stir-Fry", 170, 210, 245, 11.5, 12.0, 16.5, 1.5, 4.0, 610, 210, 185, 1.0, 24.0,
        {"paneer": 95, "capsicum": 24, "onion": 20, "soy_sauce": 10, "chilli_sauce": 10, "garlic": 6, "cooking_oil": 12},
        {"paneer": 115, "capsicum": 26, "onion": 22, "soy_sauce": 13, "chilli_sauce": 12, "garlic": 8, "cooking_oil": 18}),
    "Schezwan fried rice": ("Indo-Chinese", "Vegetarian", "Wok Tossed Rice", 220, 280, 175, 4.0, 26.5, 5.8, 2.2, 2.0, 540, 130, 22, 1.1, 8.0,
        {"rice": 140, "schezwan_sauce": 20, "carrot": 18, "cabbage": 18, "capsicum": 12, "spring_onion": 8, "cooking_oil": 10},
        {"rice": 175, "schezwan_sauce": 26, "carrot": 20, "cabbage": 20, "capsicum": 14, "spring_onion": 10, "cooking_oil": 15}),
    "Schezwan noodles": ("Indo-Chinese", "Vegetarian", "Wok Tossed Noodles", 220, 280, 180, 4.8, 27.5, 5.6, 2.4, 2.2, 560, 145, 24, 1.3, 9.0,
        {"noodles": 140, "schezwan_sauce": 20, "cabbage": 20, "carrot": 16, "capsicum": 12, "spring_onion": 8, "cooking_oil": 10},
        {"noodles": 175, "schezwan_sauce": 26, "cabbage": 22, "carrot": 18, "capsicum": 14, "spring_onion": 10, "cooking_oil": 15}),
    "Hakka noodles": ("Indo-Chinese", "Vegetarian", "Wok Tossed Noodles", 220, 280, 168, 4.6, 26.0, 4.8, 2.2, 1.6, 480, 135, 22, 1.2, 8.0,
        {"noodles": 145, "cabbage": 22, "carrot": 18, "capsicum": 14, "soy_sauce": 8, "garlic": 5, "cooking_oil": 8},
        {"noodles": 180, "cabbage": 24, "carrot": 20, "capsicum": 16, "soy_sauce": 11, "garlic": 7, "cooking_oil": 14}),
    "Spring rolls": ("Chinese", "Vegetarian", "Deep Fried", 120, 150, 255, 5.2, 29.0, 13.0, 2.4, 2.2, 430, 160, 28, 1.5, 6.0,
        {"maida": 45, "cabbage": 32, "carrot": 18, "noodles": 15, "soy_sauce": 6, "cooking_oil": 14},
        {"maida": 55, "cabbage": 38, "carrot": 20, "noodles": 18, "soy_sauce": 8, "cooking_oil": 20}),
    "Chicken lollypop": ("Indo-Chinese", "Non-Vegetarian", "Deep Fried", 150, 190, 265, 19.5, 10.5, 16.0, 0.8, 3.0, 590, 235, 18, 1.4, 5.0,
        {"chicken": 105, "cornflour": 16, "chilli_sauce": 10, "garlic": 6, "ginger": 5, "cooking_oil": 15},
        {"chicken": 130, "cornflour": 20, "chilli_sauce": 14, "garlic": 8, "ginger": 6, "cooking_oil": 22}),
    "Honey chilli potato": ("Indo-Chinese", "Vegetarian", "Fried & Glazed", 170, 210, 235, 3.2, 33.5, 9.8, 2.4, 10.5, 460, 320, 20, 1.1, 14.0,
        {"potato": 115, "cornflour": 16, "honey": 12, "chilli_sauce": 10, "sesame_seeds": 4, "cooking_oil": 13},
        {"potato": 140, "cornflour": 20, "honey": 15, "chilli_sauce": 12, "sesame_seeds": 5, "cooking_oil": 18}),
    "Dragon chicken": ("Indo-Chinese", "Non-Vegetarian", "Stir-Fry", 170, 210, 240, 17.5, 12.0, 13.5, 1.2, 4.2, 620, 265, 24, 1.6, 12.0,
        {"chicken": 100, "cashew": 14, "chilli_sauce": 14, "capsicum": 16, "garlic": 6, "cooking_oil": 14, "cornflour": 12},
        {"chicken": 120, "cashew": 18, "chilli_sauce": 18, "capsicum": 18, "garlic": 8, "cooking_oil": 19, "cornflour": 15}),
    "Manchow soup": ("Indo-Chinese", "Vegetarian", "Simmered Broth", 240, 280, 68, 2.2, 9.5, 2.4, 1.4, 1.6, 520, 145, 20, 0.8, 7.0,
        {"water": 160, "cabbage": 22, "carrot": 16, "noodles": 16, "soy_sauce": 10, "garlic": 8, "cornflour": 8, "cooking_oil": 4},
        {"water": 185, "cabbage": 24, "carrot": 18, "noodles": 20, "soy_sauce": 12, "garlic": 9, "cornflour": 10, "cooking_oil": 6}),
    "Sweet corn soup": ("Chinese", "Vegetarian", "Simmered Broth", 240, 280, 72, 2.4, 12.5, 1.6, 1.6, 3.2, 440, 155, 16, 0.6, 5.0,
        {"water": 165, "sweet_corn": 45, "carrot": 14, "cornflour": 10, "spring_onion": 6, "cooking_oil": 3},
        {"water": 190, "sweet_corn": 55, "carrot": 16, "cornflour": 12, "spring_onion": 7, "cooking_oil": 5}),
    "Hot and sour soup": ("Chinese", "Vegetarian", "Simmered Broth", 240, 280, 58, 2.8, 7.8, 1.8, 1.2, 1.5, 580, 165, 24, 0.9, 6.0,
        {"water": 165, "mushroom": 24, "tofu": 20, "cabbage": 16, "soy_sauce": 10, "vinegar": 8, "cornflour": 8},
        {"water": 190, "mushroom": 28, "tofu": 24, "cabbage": 18, "soy_sauce": 12, "vinegar": 10, "cornflour": 10}),
    "Kung pao chicken": ("Chinese", "Non-Vegetarian", "Wok Stir-Fry", 180, 220, 195, 17.5, 9.5, 9.8, 1.8, 3.5, 560, 285, 22, 1.5, 14.0,
        {"chicken": 105, "peanuts": 16, "capsicum": 22, "soy_sauce": 12, "garlic": 6, "cooking_oil": 11, "dried_chilli": 4},
        {"chicken": 125, "peanuts": 20, "capsicum": 24, "soy_sauce": 15, "garlic": 8, "cooking_oil": 16, "dried_chilli": 5}),
    "Sweet and sour chicken": ("Chinese", "Non-Vegetarian", "Battered & Glazed", 180, 220, 205, 14.5, 19.5, 7.5, 1.0, 12.0, 480, 220, 18, 1.1, 15.0,
        {"chicken": 95, "pineapple": 22, "capsicum": 18, "tomato_sauce": 20, "cornflour": 16, "vinegar": 8, "cooking_oil": 10},
        {"chicken": 115, "pineapple": 26, "capsicum": 20, "tomato_sauce": 25, "cornflour": 20, "vinegar": 10, "cooking_oil": 15}),
    "Mapo tofu": ("Chinese", "Non-Vegetarian", "Braised in Chili Oil", 190, 230, 145, 10.5, 5.5, 9.2, 1.2, 1.5, 610, 215, 145, 1.8, 4.0,
        {"tofu": 115, "chicken": 30, "chilli_sauce": 16, "soy_sauce": 10, "garlic": 6, "spring_onion": 8, "cooking_oil": 10},
        {"tofu": 135, "chicken": 35, "chilli_sauce": 20, "soy_sauce": 12, "garlic": 8, "spring_onion": 10, "cooking_oil": 16}),
    "Chow mein": ("Chinese", "Vegetarian", "Wok Stir-Fried Noodles", 220, 280, 172, 5.4, 25.5, 5.2, 2.4, 1.8, 510, 160, 28, 1.4, 10.0,
        {"noodles": 140, "cabbage": 26, "carrot": 18, "soy_sauce": 12, "garlic": 5, "spring_onion": 8, "cooking_oil": 9},
        {"noodles": 175, "cabbage": 30, "carrot": 22, "soy_sauce": 15, "garlic": 7, "spring_onion": 10, "cooking_oil": 15}),
    "Dim sum": ("Chinese", "Non-Vegetarian", "Steamed", 140, 180, 185, 9.5, 22.0, 6.5, 1.2, 1.5, 420, 150, 24, 1.2, 3.0,
        {"maida": 55, "chicken": 50, "cabbage": 16, "soy_sauce": 8, "ginger": 5, "sesame_oil": 4},
        {"maida": 68, "chicken": 64, "cabbage": 20, "soy_sauce": 10, "ginger": 6, "sesame_oil": 6}),
    "Wonton soup": ("Chinese", "Non-Vegetarian", "Simmered Broth", 250, 300, 82, 5.8, 9.5, 2.2, 0.8, 0.8, 560, 145, 22, 0.9, 4.0,
        {"water": 165, "maida": 25, "chicken": 35, "spinach": 16, "soy_sauce": 8, "spring_onion": 6},
        {"water": 195, "maida": 30, "chicken": 42, "spinach": 20, "soy_sauce": 10, "spring_onion": 8}),
    "Baozi": ("Chinese", "Vegetarian", "Steamed Buns", 140, 180, 225, 7.2, 39.5, 4.0, 1.8, 4.5, 360, 130, 24, 1.5, 2.0,
        {"maida": 75, "cabbage": 28, "mushroom": 16, "soy_sauce": 8, "sugar": 6, "cooking_oil": 5},
        {"maida": 95, "cabbage": 35, "mushroom": 20, "soy_sauce": 10, "sugar": 8, "cooking_oil": 7}),
    "Roast duck": ("Chinese", "Non-Vegetarian", "Roasted", 160, 200, 290, 21.0, 3.5, 21.5, 0.0, 2.5, 490, 240, 14, 2.4, 0.0,
        {"duck": 135, "honey": 8, "soy_sauce": 10, "ginger": 5, "garlic": 4},
        {"duck": 168, "honey": 10, "soy_sauce": 12, "ginger": 6, "garlic": 5}),
    "Orange chicken": ("Chinese", "Non-Vegetarian", "Battered & Glazed", 180, 220, 235, 14.0, 24.5, 9.2, 0.8, 12.5, 470, 210, 18, 1.1, 14.0,
        {"chicken": 95, "orange_juice": 28, "cornflour": 20, "sugar": 12, "soy_sauce": 8, "cooking_oil": 14},
        {"chicken": 115, "orange_juice": 34, "cornflour": 24, "sugar": 16, "soy_sauce": 10, "cooking_oil": 19}),
    "Egg drop soup": ("Chinese", "Non-Vegetarian", "Simmered Broth", 230, 270, 52, 3.8, 3.5, 2.4, 0.2, 0.5, 490, 95, 24, 0.8, 1.0,
        {"water": 170, "egg": 42, "cornflour": 8, "spring_onion": 6, "soy_sauce": 4},
        {"water": 198, "egg": 50, "cornflour": 10, "spring_onion": 7, "soy_sauce": 5}),
}


def build_v7():
    os.makedirs(V7_DIR, exist_ok=True)
    master_v6 = pd.read_csv(os.path.join(V6_DIR, "food_and_nutrition_master_v6.csv"))
    train_v6 = pd.read_csv(os.path.join(V6_DIR, "train.csv"))
    val_v6 = pd.read_csv(os.path.join(V6_DIR, "val.csv"))
    test_v6 = pd.read_csv(os.path.join(V6_DIR, "test.csv"))
    with open(os.path.join(V6_DIR, "dishes_ingredients_map_v6.json"), encoding="utf-8") as f:
        d_map_v7 = json.load(f)
    with open(os.path.join(V6_DIR, "home_hotel_recipes_v6.json"), encoding="utf-8") as f:
        hh_v7 = json.load(f)

    new_master_rows, new_train_rows, new_val_rows, new_test_rows = [], [], [], []
    base_cols = list(master_v6.columns)

    for idx, (name, spec) in enumerate(CHINESE_RECIPES.items()):
        fid = 233 + idx
        cat, diet, method, hw, htw, cal, p, c, f, fib, sug, sod, pot, calc, iron, vitc, h_w, ht_w = spec
        ings_list = list(h_w.keys())
        ings_tok = ";".join(ings_list)
        ings_disp = ", ".join(k.replace("_", " ").title() for k in ings_list)

        mrow = {col: 0.0 for col in base_cols}
        mrow.update({
            "food_id": fid, "food_name": name, "category": cat, "group_category": cat,
            "diet_type": diet, "fitness_goal": "Balanced Meal",
            "calories_kcal": cal, "protein_g": p, "carbohydrates_g": c, "fat_g": f,
            "fiber_g": fib, "sugar_g": sug, "net_carbs_g": round(max(0.0, c - fib), 1),
            "saturated_fat_g": round(f * 0.28, 1), "monounsaturated_fat_g": round(f * 0.45, 1),
            "polyunsaturated_fat_g": round(f * 0.27, 1), "trans_fat_g": 0.0,
            "cholesterol_mg": 35.0 if diet == "Non-Vegetarian" else 0.0,
            "sodium_mg": sod, "potassium_mg": pot, "calcium_mg": calc, "iron_mg": iron,
            "magnesium_mg": 24.0, "zinc_mg": 0.9, "phosphorus_mg": 70.0, "vitamin_a_mcg": 20.0,
            "vitamin_c_mg": vitc, "vitamin_d_mcg": 0.0, "vitamin_e_mg": 0.8,
            "vitamin_b1_thiamine_mg": 0.1, "vitamin_b6_mg": 0.12, "vitamin_b9_folate_mcg": 22.0,
            "vitamin_b12_mcg": 0.2 if diet == "Non-Vegetarian" else 0.0, "water_moisture_g": 55.0,
            "ingredients": ings_disp,
        })
        new_master_rows.append(mrow)

        for target_list, style, mult in [(new_train_rows, "home_style", 1.0), (new_train_rows, "hotel_style", 1.18), (new_val_rows, "standard", 1.05), (new_test_rows, "standard", 1.0)]:
            target_list.append({
                "food_id": fid, "food_name": name, "category": cat, "recipe_type": style,
                "ingredients_tokens": ings_tok, "ingredients_display": ings_disp,
                "calories_kcal": round(cal * mult, 1), "protein_g": round(p * mult, 1),
                "carbohydrates_g": round(c * mult, 1), "fat_g": round(f * (mult + (0.08 if style == "hotel_style" else 0.0)), 1),
                "fiber_g": fib, "sugar_g": sug, "sodium_mg": round(sod * mult, 1),
                "potassium_mg": pot, "calcium_mg": calc, "iron_mg": iron, "vitamin_c_mg": vitc,
            })

        full_nut = {k: mrow[k] for k in base_cols[6:34]}
        d_map_v7[name] = {
            "food_id": fid, "food_name": name, "category": cat, "group_category": cat,
            "diet_type": diet, "fitness_goal": "Balanced Meal", "portion_size": f"1 serving (~{hw}g)",
            "nutrition": full_nut, "nutrition_per_100g": dict(full_nut),
            "main_ingredients": ings_list, "ingredients": ings_list, "ingredient_display": ings_disp,
            "cooking_method": method, "food_state": "Prepared / Ready to Serve",
        }
        hh_v7[name] = {
            "food_id": fid, "food_name": name, "category": cat,
            "home": {"portion_desc": f"1 home serving (~{hw}g)", "total_weight_g": hw, "ingredients": h_w, "nutrition": dict(full_nut), "note": "Home-style preparation with controlled oil and sodium."},
            "hotel": {"portion_desc": f"1 restaurant serving (~{htw}g)", "total_weight_g": htw, "ingredients": ht_w, "nutrition": {**full_nut, "calories_kcal": round(cal * 1.18, 1), "fat_g": round(f * 1.25, 1)}, "note": "Restaurant wok preparation with higher oil and sauces."},
            "adjustable_keys": ings_list[:4],
        }

    master_v7 = pd.concat([master_v6, pd.DataFrame(new_master_rows)], ignore_index=True)
    train_v7 = pd.concat([train_v6, pd.DataFrame(new_train_rows)], ignore_index=True)
    val_v7 = pd.concat([val_v6, pd.DataFrame(new_val_rows)], ignore_index=True)
    test_v7 = pd.concat([test_v6, pd.DataFrame(new_test_rows)], ignore_index=True)

    all_tokens = sorted({t.strip().lower() for df in (train_v7, val_v7, test_v7) for s in df["ingredients_tokens"].dropna() for t in str(s).split(";") if t.strip()})
    vocab_v7 = pd.DataFrame([{"ingredient_id": i, "ingredient_key": tok, "display_name": tok.replace("_", " ").title()} for i, tok in enumerate(all_tokens)])

    master_v7.to_csv(os.path.join(V7_DIR, "food_and_nutrition_master_v7.csv"), index=False)
    train_v7.to_csv(os.path.join(V7_DIR, "train.csv"), index=False)
    val_v7.to_csv(os.path.join(V7_DIR, "val.csv"), index=False)
    test_v7.to_csv(os.path.join(V7_DIR, "test.csv"), index=False)
    vocab_v7.to_csv(os.path.join(V7_DIR, "ingredients_vocabulary_v7.csv"), index=False)
    with open(os.path.join(V7_DIR, "dishes_ingredients_map_v7.json"), "w", encoding="utf-8") as f:
        json.dump(d_map_v7, f, indent=2)
    with open(os.path.join(V7_DIR, "home_hotel_recipes_v7.json"), "w", encoding="utf-8") as f:
        json.dump(hh_v7, f, indent=2)

    v7_yaml = {
        "version": 7.0,
        "description": "Ingredient Identification & Comprehensive Nutrition Dataset Version 7 (258 Classes Aligned 1-to-1 with YOLO V7)",
        "num_foods": len(master_v7), "num_ingredients": len(vocab_v7),
        "total_samples": len(train_v7) + len(val_v7) + len(test_v7),
        "train_samples": len(train_v7), "val_samples": len(val_v7), "test_samples": len(test_v7),
        "nutrition_targets": NUT_TARGETS,
        "names": {int(r["food_id"]): r["food_name"] for _, r in master_v7.iterrows()},
        "ingredients": {int(r["ingredient_id"]): r["display_name"] for _, r in vocab_v7.iterrows()},
    }
    with open(os.path.join(V7_DIR, "dataset.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(v7_yaml, f, sort_keys=False, allow_unicode=True)

    print(f"Built V7 Ingredient Dataset: num_foods={len(master_v7)}, num_ingredients={len(vocab_v7)}, train/val/test={len(train_v7)}/{len(val_v7)}/{len(test_v7)}")


if __name__ == "__main__":
    build_v7()

