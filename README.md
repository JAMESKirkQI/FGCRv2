# FGCRv2

This is the official codebase for our paper "FGCRv2: An Empirical Study of Accelerating Convergence of Lightweight Vision Transformers by Information Bottleneck".

<p>
<a href="https://link.springer.com/chapter/10.1007/978-981-96-9856-1_43"><img src="https://img.shields.io/badge/publication-Paper-<color>"></a> 
</p>

<p>
  <a href="#news">News</a> |
  <a href="#introduction">Introduction</a> |
  <a href="#overview">Overview</a> |
  <a href="#getting_started">Getting Started</a> |
  <a href="#citation">Citation</a> |
  <a href="#acknowledge">Acknowledge</a>
</p >

> [**FGCRv2: An Empirical Study of Accelerating Convergence of Lightweight Vision Transformers by Information Bottleneck**]()  
> Zhang Jin, Cao Qi, Sun Cheng

> [**Information Bottleneck Driven Masked Autoencoders for Data-Efficient Auxiliary Learning**](https://link.springer.com/chapter/10.1007/978-981-96-9856-1_43)  
> Cao Qi, Liu Wenzheng, Sun Cheng, Wei Jianhao, Zhang Jin  
> *ICIC 2025*

<h2 id="news">🎉 News</h2>

* **`2026.6`:** Code & models of FGCRv2 are released!
* **`2025.7`:** Our paper is accepted by *ICIC 2025*!
* **`2025.4`:** Code & models of FGCRv1 are released!

<h2 id="introduction">✨ Introduction</h2>

**FGCRv2** revisit self-supervised auxiliary learning from the Information Bottleneck principle and present a local-global multi-view Feature-Guided Consistent Reconstruction method that accelerates the convergence of lightweight ViTs under resource constraints while providing useful implicit inductive bias.

<div style="text-align: center">
  <img alt="Models" src="models.jpg" width="500" />
</div>

* We provide efficient auxiliary learning for lightweight vision transformers in limited data.
* We refine a robust local reconstruction target to capture the semantic feature.
* We design an unbiased global information bottleneck to mitigate model hallucination.
* We introduce the switch strategy that balances computational overhead and accuracy.
* The empirical study covers several vision transformers and 13 benchmark datasets.

<h2 id="overview">🌈 Overview</h2>

![Overview of Feature-Guided Consistent Reconstruction (FGCRv2)](archtecture.jpg)

<h2 id="getting_started">📋 Getting Started</h2>

### Installation

Create the conda environment and install the necessary packages:

```
conda env create -f environment.yml -n FGCRv2
```

or alternatively

```
conda create -n FGCRv2 python>=3.10
pip install -r requirements.txt -f https://download.pytorch.org/whl/torch_stable.html
```

### Data preparation

We provide code for training on ImageNet-1K, CIFAR10, CIFAR100, SVHN, [Flowers102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/), [DomainNet](https://ai.bu.edu/M3SDA), [ChaoYang](https://bupt-ai-cz.github.io/HSA-NRL), PMNIST([PneumoniaMNIST](https://medmnist.com/)). CIFAR10, CIFAR100 and SVHN will be automatically downloaded using torchvision, others must be downloaded separately. 

Download and extract ImageNet train and val images from http://image-net.org/.
The directory structure is the standard layout for the torchvision [`datasets.ImageFolder`](https://pytorch.org/docs/stable/torchvision/datasets.html#imagefolder), and the training and validation data is expected to be in the `train/` folder and `val/` folder respectively:

```
/path/to/imagenet/
  train/
    class1/
      img1.jpeg
    class2/
      img2.jpeg
  val/
    class1/
      img3.jpeg
    class2/
      img4.jpeg
```

### Pretrained model weights and fine-tuning

We provide a decoder pre trained weight (MAE) with 128 dimensions, depth of 2, and attention head of 16 on ImageNet with 100 epochs. FGCR is the best weight we presented in our paper.

| Model                                                                                                      | Pretraining Dataset | Fine-tuning Command                                                                                  |
| ---------------------------------------------------------------------------------------------------------- | ------------------- | ---------------------------------------------------------------------------------------------------- |
| MAE(ViT-T) ([weights](https://drive.google.com/file/d/110dooY8dOzStyQcrquWxigi0_s4lfh5r/view?usp=sharing)) | ImageNet-1k         | `python main_scratch.py -u --data_path imagenet --resume mae_vit_tiny.pth`                           |
| MAE(ViT-S) ([weights](https://drive.google.com/file/d/1QRH6PPBr0lOxdfBB3m2JfWaFNK1JfXvR/view?usp=sharing)) | ImageNet-1k         | `python main_scratch.py -u --data_path imagenet --resume mae_vit_small.pth`                          |
| FGCRv1(ViT-T)                                                                                              | ImageNet-1k         | `python main_two_branch.py -u --views 3 --data_path flowers102 --resume mae_vit_tiny.pth`            |
| FGCRv1(ViT-S)                                                                                              | ImageNet-1k         | `python main_two_branch.py -u --views 3 --data_path flowers102 --resume mae_vit_small.pth`           |
| FGCRv2(ViT-T)                                                                                              | ImageNet-1k         | `python main_two_branch.py -u --views 3 --data_path flowers102 --FGCRv2 --resume mae_vit_tiny.pth`   |
| FGCRv2(ViT-S)                                                                                              | ImageNet-1k         | `python main_two_branch.py -u --views 3 --data_path flowers102 --FGCRv2  --resume mae_vit_small.pth` |

### Evaluation models

| Model                                                                                                          | Training Dataset           | Training Times    | Evaluation Command                                                                                        |
| -------------------------------------------------------------------------------------------------------------- | -------------------------- | ----------------- | --------------------------------------------------------------------------------------------------------- |
| ViT-T (MAE) ([weights](https://drive.google.com/file/d/1wH1g47g0_GNLL2DYNdkoqrpsq7isVULG/view?usp=sharing))    | ImageNet-1k (SSL+FT)       | &times;2          | `python main_scratch.py --data_path imagenet --resume mae_vit_tiny_ft.pth --eval --model vit_tiny`        |
| ViT-T (FGCRv1) ([weights](https://drive.google.com/file/d/13fNvXgV7k8rOxTI6i-PaI5rMNQ76Q1_0/view?usp=sharing)) | ImageNet-1k (from Scratch) | &times;1.75       | `python main_two_branch.py --data_path imagenet --resume FGCRv1_vit_tiny.pth --eval --model mae_vit_tiny` |
| ViT-T (FGCRv2) ([weights](https://drive.google.com/file/d/1IiGEsSj88L5iBu1ebdSFowb7D8tc8YC2/view?usp=sharing)) | ImageNet-1k (from Scratch) | lower &times;1.75 | `python main_two_branch.py --data_path imagenet --resume FGCRv2_vit_tiny.pth --eval --model mae_vit_tiny` |

### Training models from scratch

To train ViT-Tiny with Self-Supervised Auxiliary Task on ImageNet-1k using 8 GPUs run the following command:

```
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m torch.distributed.launch --nproc_per_node=8 main_two_branch.py --data_path imagenet --version FGCR --epochs 100 --model fgcr_vit_tiny
```

To train ViT-Tiny with Self-Supervised Auxiliary Task on ImageNet-1k using single GPU run the following command:

```
CUDA_VISIBLE_DEVICES=0
python -u main_two_branch.py \
--data_path imagenet \
--nb_classes 1000 \
--model fgcr_vit_tiny \
--views 3 \
--epochs 100 \
--joint_epochs 50 \
--version FGCRv2 \
--FGCRv2
```

To train ViT-Tiny from scratch on ImageNet-1k using single GPU run the following command:

```
CUDA_VISIBLE_DEVICES=0
python -u main_scratch.py \
--data_path imagenet \
--nb_classes 1000 \
--model vit_tiny \
--version scratch \
--epochs 100 
```

Available arguments for `--data_path` are `/path/to/imagenet`, `c10`, `c100`,`flowers102`, `svhn`, `domainnet`, `chaoyang`, `pmnist`. Other datasets can be added in `datas/datasets.py`.

Available arguments for `--model` are `fgcr_vit_tiny`, `fgcr_vit_small`, `fgcr_vit_base`, `fgcr_vit_large`, `fgcr_vit_huge`.

<h2 id="citation">🏷️ Citation</h2>

Please cite the following paper if this repo helps your research:

```bibtex
@inproceedings{cao2025information,
  title={Information Bottleneck Driven Masked Autoencoders for Data-Efficient Auxiliary Learning},
  author={Cao, Qi and Liu, Wenzheng and Sun, Chen and Wei, Jianhao and Zhang, Jin},
  booktitle={International Conference on Intelligent Computing},
  pages={514--525},
  year={2025},
  organization={Springer}
}

@article{FGCRv2,
  title={FGCRv2: An Empirical Study of Accelerating Convergence of Lightweight Vision Transformers by Information Bottleneck},
  to be continue...
}
```

<h2 id="acknowledge">🤝 Acknowledge</h2>

We thank for the code implementation from [timm](https://github.com/rwightman/pytorch-image-models), [MAE](https://github.com/facebookresearch/mae/tree/main), [MAE-Lite](https://github.com/wangsr126/MAE-Lite), [SSAT](https://github.com/dominickrei/Limited-data-vits), [FGCRv1](https://github.com/JAMESKirkQI/FGCR).

### License

This repo is released under the Apache 2.0 license. Please see the LICENSE file for more information.
