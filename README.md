<p align="center">
  <h1 align="center">Difference-Attention Graph Convolutional Network for Skeleton-based Gesture Recognition</h1>
  <p align="center">
    Yadong Wang, Mingxin Yu, Ning Li, Eryang Gao, Guofang Wang, Lianqing Zhu
    <br>
  </p>
  <h2 align="center">Journal of King Saud University Computer and Information Sciences, 2025</h2>
  <h3 align="center"><a href="https://link.springer.com/article/10.1007/s44443-025-00385-9">📄[Paper]</a> | <a href="https://github.com/WYDHWYDH/DA-GCN-Gesture">💻[Code]</a></h3>
  <div align="center"></div>
</p>

<div align=center>
<img src="fig.png"/>
</div>

# Prerequisites
You can install all dependencies by running ```pip install -r requirements.txt```  <br />
Then, you need to install torchlight by running ```pip install -e torchlight```  <br />

# Data Preparation
## Download datasets:
1. **SHREC'17 Track** dataset from [http://www-rech.telecom-lille.fr/shrec2017-hand/](http://www-rech.telecom-lille.fr/shrec2017-hand/) <br />
2. **DHG-14/28** dataset from [http://www-rech.telecom-lille.fr/DHGdataset/](http://www-rech.telecom-lille.fr/DHGdataset/) <br />
3. **FPHA** dataset from [https://guiggh.github.io/publications/first-person-hands/](https://guiggh.github.io/publications/first-person-hands/) <br />

## Data Processing
Put downloaded data into the following directory structure:
```
- data/
  - shrec/
    - shrec17_dataset/
      - HandGestureDataset_SHREC2017/
        - gesture_1
          ...
  - DHG14-28/
    - DHG14-28_dataset/
      - gesture_1
        ...
  - FPHA/
    - FPHA_dataset/
      ...
```

# Training
You can change the configuration in the yaml file and in the main function.
## SHREC'17 Track dataset:
Run ```python main.py --device 0 --config ./config/shrec17/shrec17.yaml``` <br />
## DHG-14/28 dataset:
Run ```python main.py --device 0 --config ./config/dhg14-28/DHG14-28.yaml``` <br />
## FPHA dataset:
Run ```python main.py --device 0 --config ./config/fpha/fpha.yaml``` <br />

# Testing
```
python main.py --device 0 --config <config.yaml> --phase test --weights <work_dir>/<weight.pt>
```

# Citation
If you find this work useful for your research, please cite our paper:
```bibtex
@article{wang2025difference,
  title={Difference-attention graph convolutional network for skeleton-based gesture recognition},
  author={Wang, Yadong and Yu, Mingxin and Li, Ning and Gao, Eryang and Wang, Guofang and Zhu, Lianqing},
  journal={Journal of King Saud University Computer and Information Sciences},
  volume={37},
  number={10},
  pages={347},
  year={2025},
  publisher={Springer},
  doi={10.1007/s44443-025-00385-9}
}
```

# Acknowledgement
Our project is based on the [TD-GCN](https://github.com/liujf69/TD-GCN-Gesture), [CTR-GCN](https://github.com/Uason-Chen/CTR-GCN). <br />

# Contact
For any questions, feel free to contact.
