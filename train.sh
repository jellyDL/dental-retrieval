python train/train_scan2cad.py \
--cad_dir ~/Datasets/Crown_Pair_Dataset_2026_0105/CAD \
--scan_dir ~/Datasets/Crown_Pair_Dataset_2026_0105/SCAN \
--val_cad_dir ~/Datasets/Crown_Pair_Dataset_2026_0105/CAD \
--val_scan_dir ~/Datasets/Crown_Pair_Dataset_2026_0105/SCAN \
--model dgcnn \
--batch_size 2 \
--epochs 1000 \
--lr 0.001
# --resume /home/jelly/Projects/dental-retrieval/checkpoints/final.pth
