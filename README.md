# ColonSplat: Reconstruction of Peristaltic Motion in Colonoscopy with Dynamic Gaussian Splatting  (WACV2027)

## Clone repository

```bash
git clone --recursive https://github.com/wMito/ColonSplat.git
cd ColonSplat
```

## Environment

Install conda environment. Please note we use gaussian rasterizer from https://github.com/HKUST-SAIL/RaDe-GS.  

```bash
conda create -n env python=3.9 
conda activate env

pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu121

python -m pip install "setuptools<81"
pip install cuvs-cu12 --extra-index-url https://pypi.nvidia.com

pip install -r requirements.txt

pip install --no-build-isolation submodules/diff-gaussian-rasterization-radegs
pip install --no-build-isolation submodules/simple-knn

```

## To run training, testing and visualisation simply run:
```bash
# Train on C3VDv2
bash run.sh
# Train on DynamicColon
bash run_custom_ds.sh
```

## Data:  

All data used in our work is available here: https://zenodo.org/records/18763383

We also evaluated our method on EndoMapper data (https://www.synapse.org/Synapse:syn26707219/wiki/615178). We used estimated camera poses from Sequence 33 (colmap cluster 1, 6 and 7) and Sequence 34 (cluster 25, 33 and 38). We evaluated using typical train-test split, i.e. every 8-th camera for testing but also tested more challenging splits where 8 subsequent frames went to training and then 4 for testing. We were aiming to better understand how well the model can generalize the training data.

## Acknowledgements:  
We thank the authors of publicly available repositories: 
- [ENDO-4DGX](https://github.com/lastbasket/Endo-4DGX). 
- [EndoPlanar](https://github.com/ThatphumCpre/EndoPlanar)
- [SurgicalGS](https://github.com/neneyork/SurgicalGS)
- [Endo-4DGS](https://github.com/lastbasket/Endo-4DGS)
- [Deform3DGS](https://github.com/jinlab-imvr/Deform3DGS)
- [RADE-GS](https://github.com/HKUST-SAIL/RaDe-GS)
- [C3VDv2](https://durrlab.github.io/C3VDv2/) - we used C3VDv2 meshes to create DynamicColon.


## Implementation notes on fair comparison with baselines
- We noticed diffrent baselines have differently implemented `LPIPS` measurement (input normalization). We pass image in range 0-1 and use normalization inside model. We applied the same computation for all baselines (see how we do it in `utils/image_utils.py/lpips_score`).  
- For fair comparison of geometry, we do not use densification and pruning for baseline methods on DynamicColon. We mostly do not want to prune Gaussians which could potentially lower the scores CH and HD95 for other baselines. We densely initialize Gaussians with point cloud from Blender which should be sufficient for reconstruction.  
- Baseline methods handle depth differently - some relying on normalized depth, others on metric depth - their original depth losses are not always directly compatible with AnyDepth/ColonCrafter depth maps. This in practice led to convergence issues. To ensure a fair comparison, we apply the same L1 depth loss on normalized depth maps across all methods. We also tune depth loss weights and training iterations for each baseline to obtain the most satisfactory renderings and consistent geometry for each method.
