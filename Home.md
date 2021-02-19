Welcome to the PyTorch-Best_Practices wiki!
## ToDo
* Calculate Loss
* DataLoader
* RunTime Optimization
* Multi GPU
* Transfer Learning
* Tensorboard
* Hyperparameter Tuning
* Performance Profiling

## Tutorials
Offical: 
[PyTorch Tutorials](https://pytorch.org/tutorials/)

This is a curated list of tutorials, projects, libraries, videos, papers, books
[The incredible PyTorch](https://github.com/ritchieng/the-incredible-pytorch)

This repository introduces the fundamental concepts of PyTorch
[Examples](https://github.com/jcjohnson/pytorch-examples)


## Do's and Don't's
**Avoid Numpy Code in the forward method of a nn.Module**
> Numpy runs on the CPU and is slower than torch code. Since torch has been developed with being similar to numpy in mind most numpy functions are supported by PyTorch already.

**Separate the DataLoader from the main Code**
> The data loading pipeline should be independent of your main training code. PyTorch uses background workers for loading the data more efficiently and without disturbing the main training process.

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
