[Detailed guide by Amnon Geifman](https://deci.ai/the-correct-way-to-measure-inference-time-of-deep-neural-networks/?utm_referrer=https%3A%2F%2Fwww.google.com%2F)

## Asynchronous execution
GPU operations are asynchronous by default. More specifically, when calling a function using a GPU, the operations are enqueued to the specific device, but not necessarily to other devices. This allows us to execute computations in parallel on the CPU or another GPU.

> The effect of asynchronous execution is invisible to the user; but, when it comes to time measurements, it can be the cause of many headaches. When you calculate time with the “time” library in Python, the measurements are performed on the CPU device. Due to the asynchronous nature of the GPU, the line of code that stops the timing will be executed before the GPU process finishes. As a result, the timing will be inaccurate or irrelevant to the actual inference time.

## GPU warm-up
A modern GPU device can exist in one of several different power states. When the GPU is not being used for any purpose and persistence mode (i.e., which keeps the GPU on) is not enabled, the GPU will automatically reduce its power state to a very low level, sometimes even a complete shutdown. In lower power state, the GPU shuts down different pieces of hardware, including memory subsystems, internal subsystems, or even compute cores and caches. Naturally, we don’t want to measure such side effects because the timing is not accurate.

## Best in practice Measuring Inference Time
```python
# Init loggers
starter = torch.cuda.Event(enable_timing=True)
ender = torch.cuda.Event(enable_timing=True)
repetitions = 300
timings=np.zeros((repetitions,1))

# either use a "dummy_input" or a real input with required resolution
input = torch.randn(1,3,224,224, dtype=torch.float).to(device)

# GPU-Warmup
for _ in range(10):
    _ = model(input)

# Inference
model.eval()
with torch.no_grad():
    for rep in range(repetitions):
        starter.record()
        _ = model(input)
        ender.record()

        # wait for GPU sync
        torch.cuda.synchronize()

        curr_time = starter.elapsed_time(ender)
        timings[rep] = curr_time

# calculate mean and standard deviation
mean_syn = np.sum(timings) / repetitions
std_syn = np.std(timings)
```

## Best in practice Measuring Throughput Time
The throughput of a neural network is defined as the maximal number of input instances the network can process in time a unit (e.g., a second).
To find the optimal batch size, a good rule of thumb is to reach the memory limit of our GPU for the given data type.

```python
# init loggers
starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
repetitions=100
total_time = 0

# either use a "dummy_input" or a real input with required resolution
input = torch.randn(optimal_batch_size, 3,224,224, dtype=torch.float).to(device)

model.eval()
with torch.no_grad():
    for rep in range(repetitions):
        starter.record()
        _ = model(input)
        ender.record()

        # wait for GPU sync
        torch.cuda.synchronize()

        curr_time = starter.elapsed_time(ender)/1000
        total_time += curr_time
throughput = (repetitions*optimal_batch_size)/total_time
print('Final Throughput:',Throughput)
```