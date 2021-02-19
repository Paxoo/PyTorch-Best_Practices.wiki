## Do's and Don't's

[Good summary by IgorSusmelj](https://github.com/IgorSusmelj/pytorch-styleguide)

**Avoid Numpy Code in the forward method of a nn.Module**
> Numpy runs on the CPU and is slower than torch code. Since torch has been developed with being similar to numpy in mind most numpy functions are supported by PyTorch already.

**Separate the DataLoader from the main Code**
> The data loading pipeline should be independent of your main training code. PyTorch uses background workers for loading the data more efficiently and without disturbing the main training process.