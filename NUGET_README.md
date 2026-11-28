# MDNN (My Deep Neural Network)

A neural network library for C#, written from scratch. Build a model from layers, train it, save it
to JSON and use it in your application. The gradients of every layer are checked numerically and
against PyTorch.

## Features

- **Layers:** Dense, Conv, MaxPool, RNN
- **Optimizers:** SGD, Momentum, Adam
- **Losses:** MSE, CrossEntropy
- **Activations:** Linear, ReLU, LeakyReLU, Sigmoid, Tanh, Softmax, or your own
- **Regularization:** L2 weight decay and dropout
- **Training loops** with validation that keep the best model, optionally parallel across the minibatch
- **Reproducible runs** from a single seed
- **Saving and loading** in JSON, optimizer state included, so training can be resumed
- **Copies of models**, for example to try several training variants from one starting point

## Installation

The package targets .NET 9.

```
dotnet add package MDNN
```

Loss charts are in a separate package, [MDNN.Plotting](https://www.nuget.org/packages/MDNN.Plotting).

## Quick start

```csharp
using MDNN;
using MDNN.Layers;
using MDNN.Activations;
using MDNN.Optimizers;
using MDNN.Losses;

double[][] inputs  = { /* input samples */ };
double[][] targets = { /* one target per sample */ };

// Hidden layers in the list; the output layer is created from the targets
// (its size from the size of one target, its activation from the loss).
var model = new NeuralNetwork([new Dense(64, new ReLU())], new Adam(0.001), new MSE(), seed: 42);

model.Train.TrainLoop(inputs, targets, epochs: 100, miniBatchSize: 32);

Tensor prediction = model.GetResults(new Tensor(inputs[0]));

model.SaveAsJson("model");                                     // writes model.json
NeuralNetwork loaded = NeuralNetwork.LoadModel("model.json");
```

Images go in as an array of the shape [sample, height, width, channels]:

```csharp
var cnn = new NeuralNetwork(
    [new Conv(16, 3, new ReLU()), new MaxPool(2), new Dense(64, new ReLU())],
    new Adam(0.001), new CrossEntropy(), seed: 42);            // output layer: Softmax

cnn.Train.TrainLoop(images, labels, epochs: 10, miniBatchSize: 32);
```

## Upgrading from 2.0.0

Version 3.0.0 changes part of the API for working with layers. The
[changelog](https://github.com/SilM4r/MDNN/blob/main/CHANGELOG.md) has a table of what to replace
with what. Models saved by 2.0.0 load and give the same results.

## Documentation

- [Full documentation](https://github.com/SilM4r/MDNN#readme): configuration, training, parallelism,
  saving, how it works inside ([in Czech](https://github.com/SilM4r/MDNN/blob/main/README_czech.md))
- [Runnable examples](https://github.com/SilM4r/MDNN_examples): classification, regression,
  sequences (RNN), images (Conv + MaxPool)
- [Changelog](https://github.com/SilM4r/MDNN/blob/main/CHANGELOG.md)
