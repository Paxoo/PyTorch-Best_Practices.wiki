Welcome to the PyTorch-Best_Practices wiki!
## ToDo
* Custom Dataset, DataLoader ---- rotate with fixed steps
* Save/load/resume best Model
* Multi GPU
* Transfer Learning
* Tensorboard
* Hyperparameter Tuning
* Performance Profiling
* Mixed Precisioin (AMP)

## Tutorials
Offical: 
[PyTorch Tutorials](https://pytorch.org/tutorials/)

This is a curated list of tutorials, projects, libraries, videos, papers, books
[The incredible PyTorch](https://github.com/ritchieng/the-incredible-pytorch)

This repository introduces the fundamental concepts of PyTorch
[Examples](https://github.com/jcjohnson/pytorch-examples)


**How to keep my experiments reproducible?**
``` python
torch.manual_seed(seed)
np.random.seed(seed)
random.seed(seed) 
# for cuda
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False
```

[Good summary by IgorSusmelj](https://github.com/IgorSusmelj/pytorch-styleguide)
