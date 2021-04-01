[How to use TensorBoard with PyTorch](https://pytorch.org/tutorials/recipes/recipes/tensorboard_with_pytorch.html)

[Visualizing Models, Data, and Training with TensorBoard](https://pytorch.org/tutorials/intermediate/tensorboard_tutorial.html)

## Code
```python
import torch
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter()

...
# values / scalars
writer.add_scalar("Loss/train", loss, epoch)
writer.add_scalar('Accuracy/train', acc, epoch)

# image
img_grid = torchvision.utils.make_grid(images)
writer.add_image('four_fashion_mnist_images', img_grid)

# model graph
writer.add_graph(model, images)

# Hyperparameters
# hparam_dict, metric_dict
writer.add_hparams({'lr': learning_rate, 'bsize': batch_size}, {'hparam/accuracy':acc, 'hparam/loss': loss, 'hparam/SSIM': ssim})

writer.close()
```

## Run Tensorboad
> tensorboard --logdir=runs --host=IP --port=PORT