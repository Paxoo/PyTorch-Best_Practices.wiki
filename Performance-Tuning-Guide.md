[Official side](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)

[faster DL](https://efficientdl.com/faster-deep-learning-in-pytorch-a-guide/)

## General optimizations
**Avoid Numpy Code in the forward method of a nn.Module**
> Numpy runs on the CPU and is slower than torch code. Since torch has been developed with being similar to numpy in mind most numpy functions are supported by PyTorch already.

**Separate the DataLoader from the main Code**
> The data loading pipeline should be independent of your main training code. PyTorch uses background workers for loading the data more efficiently and without disturbing the main training process.

**Disable gradient calculation for validation or inference**
> PyTorch saves intermediate buffers from all operations which involve tensors that require gradients. Typically gradients aren’t needed for validation or inference - use torch.no_grad()

**Enable async data loading and augmentation**

`Setting up the DataLoader:`
> * Setting num_workers > 0 enables asynchronous data loading and overlap between the training and data loading. num_workers should be tuned depending on the workload, CPU, GPU, and location of training data.
> * DataLoader accepts pin_memory argument, which defaults to False. When using a GPU it’s better to set pin_memory=True, this instructs DataLoader to use pinned memory and enables faster and asynchronous memory copy from the host to the GPU.
> * Setting prefetch_factor > 0 enables each worker to prefetch `n` samples in advance (default = 2). It only start with the epoch, when the iterator is created. Meaning, when you do: `for sample in dataloader:`
> * persistent_workers `True` allows to maintain the workers Dataset instances alive. The data loader will not shutdown the worker processes after a dataset has been consumed once. [What are the (dis) advantages of persistent_workers](https://discuss.pytorch.org/t/what-are-the-dis-advantages-of-persistent-workers/102110/5)

**Use parameter.grad = None instead of optimizer.zero_grad()**
> Instead of calling:
> ```python
> optimizer.zero_grad()
> ```
> to zero out gradients, use the following method instead:
> ```python
> for param in model.parameters():`
>     param.grad = None
> ```
> or starting from PyTorch 1.7
> ```python
> optimizer.zero_grad(set_to_none=True)
> ```

**Disable Debugging APIs**
```python
torch.autograd.set_detect_anomaly(False)
torch.autograd.profiler.profile(enabled=False)
```


## GPU specific optimizations
**Enable cuDNN auto-tuner**

`torch.backends.cudnn.benchmark = True`
[discussion](https://discuss.pytorch.org/t/can-you-use-torch-backends-cudnn-benchmark-true-after-resizing-images/40659)
> When you enable cudnn benchmark, what it does is, before beginning the training of your model it optimizes your model based on your inputs for maximum performance on the gpu. That is why when you start training with the benchmark=True, it takes some time before the actual training starts.
> Now if your input size is changing at every iteration then it will do the optimization at every epoch, making the learning process slower.

**Using multiple GPUs**
[nGPUs](https://github.com/Paxoo/PyTorch-Best_Practices/wiki/Multiple-GPUs)

**Mixed Precision (AMP)**
[AMP](https://github.com/Paxoo/PyTorch-Best_Practices/wiki/Automatic-Mixed-Precision)