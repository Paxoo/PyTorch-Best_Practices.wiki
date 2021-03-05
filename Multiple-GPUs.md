
## DataParallel
![](https://miro.medium.com/max/1050/1*IA3JaoSzp10SHSCYRZ1IfQ.png)

### Forward
1. The mini-batch is split on GPU:0, move min-batch to all different GPUs
2. Copy model out to GPUs
3. Forward pass occurs in all different GPUs
4. Gather Outputs on GPU:0

### Backward
1. Compute loss with regards to the network outputs on GPU:0
2. Return losses to the different GPUs
3. Calculate gradients on each GPU
4. Sum up gradients on GPU:0 and use the optimizer to update model on GPU:0

## DistributedDataParallel
Official Guide for DDP: [Getting Started with Distributed Data Parallel](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)

DPP with ZeroRedundancyOptimizer for less memory usage: [Shard Optimizer States with ZeroRedundancyOptimizer](https://pytorch.org/tutorials/recipes/zero_redundancy_optimizer.html)

Blog Post: [how-to-scale-training-on-multiple-gpus](https://towardsdatascience.com/how-to-scale-training-on-multiple-gpus-dae1041f49d2)

![](https://miro.medium.com/max/792/1*ZXoCZTUmxtD_srJEwDMziA.png)
* DDP uses multiple processes, one process per GPU
* Only gradients are passed between the processes
* Each process loads its own mini-batch from disk and passes it to its GPU.
* Each GPU does its forward pass, loss and gradient calculation.
* At the end of the backwards pass, every node has the averaged gradients, ensuring that the model weights stay synchronized.

