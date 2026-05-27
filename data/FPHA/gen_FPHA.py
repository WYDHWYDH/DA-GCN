import numpy as np
import json
import os
import shutil

lable_dict = {"charge_cell_phone": 1, "flip_sponge": 2, "open_liquid_soap": 3, "pour_wine": 4, "scratch_sponge": 5,
              "unfold_glasses": 6,
              "clean_glasses": 7, "give_card": 8, 'open_milk': 9, 'prick': 10, 'sprinkle': 11, 'use_calculator': 12,
              'close_juice_bottle': 13, 'give_coin': 14, 'open_peanut_butter': 15, 'put_salt': 16, 'squeeze_paper': 17,
              'use_flash': 18,
              'close_liquid_soap': 19, 'handshake': 20, 'open_soda_can': 21, 'put_sugar': 22, 'squeeze_sponge': 23,
              'wash_sponge': 24,
              'close_milk': 25, 'high_five': 26, 'open_wallet': 27, 'put_tea_bag': 28, 'stir': 29, 'write': 30,
              'close_peanut_butter': 31, 'light_candle': 32, 'pour_juice_bottle': 33, 'read_letter': 34,
              'take_letter_from_enveloppe': 35,
              'drink_mug': 36, 'open_juice_bottle': 37, 'pour_liquid_soap': 38, 'receive_coin': 39, 'tear_paper': 40,
              'flip_pages': 41, 'open_letter': 42, 'pour_milk': 43, 'scoop_spoon': 44, 'toast_wine': 45,
              }
# 原始数据根目录
train_test = "train"
root_dir = train_test
# 保存所有 skeleton.txt 的目录
save_dir = "all_skeletons"
os.makedirs(save_dir, exist_ok=True)
count = 1
data_dict = []
for dirpath, dirnames, filenames in os.walk(root_dir):
    if "skeleton.txt" in filenames:
        file_path = os.path.join(dirpath, "skeleton.txt")

        # 获取层级文件夹名（相对路径 -> 用 _ 拼接）
        rel_path = os.path.relpath(dirpath, root_dir)
        parts = rel_path.split(os.sep)  # 分割成 ["Subject_2","charge_cell_phone","1"]
        new_name = "_".join(parts) + "_skeleton.txt"

        idx_gesture = parts[1]  # gesture
        idx_subject = parts[0]  # subject
        idx_essai = parts[2]  # essai
        idx_lable = lable_dict[parts[1]]
        # T = train_txt[i][6] # frames
        skeleton_path = file_path
        skeleton_data = np.loadtxt(skeleton_path)
        try:
            skeleton_data = skeleton_data[:, 1:]
        except:
            continue
        T = skeleton_data.shape[0]
        print(skeleton_data.shape, count)  # T * 66
        count += 1
        skeleton_data = skeleton_data.reshape([T, 21, 3])  # T*66 reshape to T*N*C(T*22*3)
        # print(skeleton_data) # T*22*3

        file_name = "g" + str(idx_gesture).zfill(2) + "s" + str(idx_subject).zfill(2) + "e" + str(idx_essai).zfill(
            2)  # filename

        data_json = {"file_name": file_name, "skeletons": skeleton_data.tolist()}  # json
        os.makedirs("./" + train_test+"_jsons" + "/", exist_ok=True)
        with open("./" + train_test+"_jsons" + "/" + file_name + ".json", 'w') as f:
            json.dump(data_json, f)

        tmp_data_dict = {"file_name": file_name, "length": T, "label":idx_lable}  # dict
        data_dict.append(tmp_data_dict)

with open(train_test + "_samples.json", 'w') as t:  # json
    json.dump(data_dict, t)
