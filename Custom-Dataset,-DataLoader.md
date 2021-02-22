PyTorch brings the ability to easily craft a custom `Dataset `object which can then be used with the built-in `DataLoader `to feed data when training a model.

## Table of Content
1. Custom Dataset Fundamentals
2. Using Torchvision Transforms
3. Using DataLoader
4. Best Practice

## Custom Dataset Fundamentals
A dataset must contain the following functions to be used by DataLoader later on.

* `__init__()` function, the initial logic happens here, assigning transforms, filtering data, etc.,
* `__getitem__()` returns the data and the labels.
* `__len__()` returns the count of samples your dataset has.

```python
from torch.utils.data.dataset import Dataset

class MyCustomDataset(Dataset):
    def __init__(self, ...):
        # stuff
        
    def __getitem__(self, index):
        # stuff

        #_getitem__() is not only restricted to return img and label
        return (img, label)

    def __len__(self):
        return count # of how many examples(images?) you have
```

## Using Torchvision Transforms
Transforms are common image transformations. They can be chained together using `Compose`. All transformations accept PIL Image, Tensor Image or batch of Tensor Images as input. Deterministic or random transformations applied on the batch of Tensor Images identically transform all the images of the batch. List of all transformations: [Link](https://pytorch.org/docs/stable/torchvision/transforms.html)

Example
```python
import torch
from torchvision import datasets, transforms

train_transforms = transforms.Compose([
        transforms.RandomCrop(size=32),
        transforms.RandomRotation(degrees=90),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    ])
train_dataset = datasets.CIFAR10(root='cifar10',
                                 train=True, 
                                 **transform=train_transforms**, 
                                 download=True)
```
Use the following code for fixed seed.
```python
import torch
torch.manual_seed(17)
```

## Using DataLoader
While the `Dataset` class is a nice way of containing data systematically, it seems that in a training loop, we will need to index or slice the dataset's samples list. This is no better than what we would do for a typical list or NumPy matrix. Rather than going down that route, PyTorch supplies another utility function called the `DataLoader` which acts as a data feeder for a Dataset object.

* Setting `num_workers > 0` enables asynchronous data loading and overlap between the training and data loading. num_workers should be tuned depending on the workload, CPU, GPU, and location of training data.
* DataLoader accepts `pin_memory` argument, which defaults to False. When using a GPU it’s better to set pin_memory=True, this instructs DataLoader to use pinned memory and enables faster and asynchronous memory copy from the host to the GPU.
* Setting `prefetch_factor > 0` enables each worker to prefetch n samples in advance (default = 2). It only start with the epoch, when the iterator is created. Meaning, when you do: `for sample in dataloader:`
* `persistent_workers` True allows to maintain the workers Dataset instances alive. The data loader will not shutdown the worker processes after a dataset has been consumed once. What are the (dis) advantages of persistent_workers

Example:
```python
train_data_loader = data.DataLoader(train_dataset, 
                                    batch_size=args.batch_size, 
                                    shuffle=True,
                                    drop_last=True,
                                    num_workers=args.num_workers)
```


