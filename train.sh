

python train/train_scan2cad.py \
--cad_dir ~/Datasets/Crown_Pair_Dataset/CAD \
--scan_dir ~/Datasets/Crown_Pair_Dataset/SCAN \
--val_cad_dir ~/Datasets/Crown_Pair_Dataset/CAD \
--val_scan_dir ~/Datasets/Crown_Pair_Dataset/SCAN \
--model  dgcnn \
--batch_size 2 \
--epochs 100 \
--lr 0.01 