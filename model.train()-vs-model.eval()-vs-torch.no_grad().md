## model.train() vs. model.eval()
Those methods are used to set layers such as BatchNorm2d or Dropout2d from training to inference mode.
Every module which inherits from nn.Module has an attribute called isTraining. .eval() and .train() just simply sets this attribute to True/ False.

`model.train()` and `model.eval()` do not change any behavior of the gradient calculations, but are used to set specific layers like dropout and batchnorm to evaluation mode (dropout won’t drop activations, batchnorm will use running estimates instead of batch statistics).

## torch.no_grad()
`torch.no_grad()` impacts the autograd engine and deactivate it. It will reduce memory usage and speed up computations.

There is also
* `torch.set_grad_enabled(True)` enable autograd engine
* `torch.set_grad_enabled(False)` disable autograd engine

to set the autograd engine "globally".

## Best practice
```python
for epoch in range(start_epoch, opt.epochs):
    # Training
    model.train()
    for batch in train_loader:
        # some code

    # Validation
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
           #some code

# Testing / inference
model.eval()
with torch.no_grad():
    for batch in test_loader:
       #some code/ inference
```