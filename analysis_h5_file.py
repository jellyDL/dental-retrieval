import argparse
from pathlib import Path

import h5py
import numpy as np

def read_h5_file(h5_path: Path):
    print(f"Reading H5 file from {h5_path}")
    with h5py.File(h5_path, "r") as h5_file:
        # for name in h5_file:
            # print("## name ", name)
        features = h5_file['embeddings'][()]
        filenames = h5_file['filenames'][()]
    return features, filenames

def main():
    
    top_num = 3
    
    h5_file_c = "features_cad.h5"
    features_c, filenames_c = read_h5_file(h5_file_c)
    
    h5_file_s = "features_scan.h5"
    features_s, filenames_s = read_h5_file(h5_file_s)
    
    print("\n========================================\n")
    
    iter = 0
    feature_s = features_s[iter]
    filename_s = filenames_s[iter]
    
    euclidean_list = []
    cosine_distance_list = []
    for iter, feature_c in enumerate(features_c):
        f_s = np.asarray(feature_s, dtype=float)
        f_c = np.asarray(feature_c, dtype=float)
        euclidean = np.linalg.norm(f_s - f_c)
        cos_sim = np.dot(f_s, f_c) / ((np.linalg.norm(f_s) * np.linalg.norm(f_c)) + 1e-12)
        cosine_distance = 1.0 - cos_sim
        euclidean_list.append((euclidean, filenames_c[iter]))
        cosine_distance_list.append((cosine_distance, filenames_c[iter]))    
        
    print("## Scan filename: ", filename_s, "\n")
    
    euclidean_list = sorted(euclidean_list, key=lambda x: x[0])
    cosine_distance_list = sorted(cosine_distance_list, key=lambda x: x[0])
    
    print(f"=== Euclidean Distance Top {top_num} ===")
    for i in range(top_num):
        dist = euclidean_list[i][0]
        file = euclidean_list[i][1].split(b'/')[-1].decode('utf-8')
        if i == 0:
            print(f"{dist:.5f}   [*] {file}")
        else:
            print(f"{dist:.5f}       {file}")
            
    print("\n----------------------------------------\n")
    
    
    print(f"=== Cosine Distance Top {top_num} ===")
    for i in range(top_num):
        dist = cosine_distance_list[i][0]
        file = cosine_distance_list[i][1].split(b'/')[-1].decode('utf-8')
        if i == 0:
            print(f"{dist:.5f}   [*] {file}")
        else:
            print(f"{dist:.5f}       {file}")
            
    print("\n----------------------------------------\n")
    
    
# def main():
#     args = parse_args()
    
#     read_h5_file(args.h5_path)
    
#     # with h5py.File(args.h5_path, "r") as h5_file:
#     #     for name in h5_file:
#     #         # print("## name ", name)
#     #         # describe_dataset(name, h5_file[name], args.stats)
#     #         data = h5_file[name]
#     #         arr = data[()]
#     #         print("arr shape:", len(arr[0]))
#     #         print("arr:", arr[0:2])
#             # flat = np.atleast_1d(arr).ravel()
#             # for i, val in enumerate(flat):
#             #     print(f"{name}[{i}] = {val}")

#     # with h5py.File(args.h5_path, "r") as h5_file:
#     #     if not args.dataset:
#     #         for name in list_datasets(h5_file):
#     #             print("## name ", name)
#     #             describe_dataset(name, h5_file[name], args.stats)
#     #         return

#     #     if args.dataset not in h5_file:
#     #         raise KeyError(f"数据集 {args.dataset} 不存在")
#     #     data = h5_file[args.dataset][:]
#     #     describe_dataset(args.dataset, data, args.stats)
#     #     print("数据示例：", data[:5])


if __name__ == "__main__":
    main()
