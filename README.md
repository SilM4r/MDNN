# MDNN (My Deep Neural Network)

MDNN is a library for designing and training neural networks in C#. It allows straightforward creation and configuration of neural network models, their training, and their subsequent integration into applications.

## Contents

- [Key features](#key-features)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Examples](#examples)
- [Model configuration](#model-configuration)
- [Adding layers](#adding-layers)
- [Regularization](#regularization)
- [Reproducibility](#reproducibility)
- [Training the model](#training-the-model)
- [Saving and loading models](#saving-and-loading-models)
- [Supporting utilities](#supporting-utilities)
- [How it works internally](#how-it-works-internally)
- [Tests](#tests)

## Key features

Supported layer types:

- Dense (fully connected)
- Convolutional (Conv)
- Max pooling (MaxPool)
- Recurrent (RNN)

Additional capabilities:

- A range of activation functions, optimizers, and loss functions
- Regularization: L2 weight decay and dropout
- Reproducible runs from a single seed
- Straightforward integration into C# projects
- Saving and loading models in JSON format
- Pre-built training loops, optionally parallel across the minibatch

## Installation

MDNN is published on NuGet. It targets .NET 9.

```
dotnet add package MDNN
```

Loss charts live in a separate package, `MDNN.Plotting` (it brings in ScottPlot, which the
core library does not need) — add it as well if you want them, see [Plotting](#plotting):

```
dotnet add package MDNN.Plotting
```

## Quick start

A minimal example that creates and trains a network:

```csharp
using MDNN;
using MDNN.Layers;
using MDNN.Optimizers;
using MDNN.Losses;
using MDNN.Activations;

double[][] inputsDataset  = { /* input samples */ };
double[][] outputDataset  = { /* corresponding targets */ };

Layer outputLayer = new Dense(1, new Linear()); // output layer
Optimizer optimizer = new SGD(0.01);            // optimization algorithm
Loss loss = new MSE();                          // loss function

uint epochs = 1000;

NeuralNetwork model = new NeuralNetwork(outputLayer, optimizer, loss);
model.Layers.Add(new Dense(8, new ReLU()));     // hidden layer

model.Train.TrainLoop(inputsDataset, outputDataset, epochs, 1);

model.SaveAsJson("save");
```

## Examples

Full, runnable examples for each task type — classification, regression, sequential data (RNN), and image data (Conv + MaxPool) — live in a separate repository:

[github.com/SilM4r/MDNN_examples](https://github.com/SilM4r/MDNN_examples)

## Model configuration

The model is created through the `NeuralNetwork` class, which is the central object for working with the network:

```csharp
// the output layer is created from the data; hidden layers added afterwards
NeuralNetwork model = new NeuralNetwork(optimizer, loss, seed: 42);

// hidden layers in the constructor; the output layer from the data, or given
NeuralNetwork model = new NeuralNetwork([new Dense(64, new ReLU())], optimizer, loss, seed: 42);
NeuralNetwork model = new NeuralNetwork([new Dense(64, new ReLU())], optimizer, loss, seed: 42,
                                        outputLayer: new Dense(10, new Softmax()));

// the output layer given, hidden layers added afterwards
NeuralNetwork model = new NeuralNetwork(outputLayer, optimizer, loss);

// all layers in one list — the last one is the output layer
NeuralNetwork model = NeuralNetwork.WithAllLayers(
    [new Dense(64, new ReLU()), new Dense(10, new Softmax())], optimizer, loss, seed: 42);
```

The list in the constructor holds only hidden layers; to give all layers including the output
layer in one list, use `NeuralNetwork.WithAllLayers` (the same model as the constructor with
`outputLayer:`). For an existing model the counterpart is `model.Layers.ReplaceAll([...])`.

Constructor parameters (all optional):

- `hiddenLayers` — the hidden layers, in order from input to output. The list holds only hidden layers, whether or not an output layer is given.
- `outputLayer` — the output layer. When not given, the model creates it from the data (see [The output layer from the data](#the-output-layer-from-the-data)).
- `optimizer` — an `Optimizer`. Defaults to `SGD(0.0001)`.
- `loss` — a loss function. Defaults to `MSE()`.
- `seed` — makes the model reproducible (see [Reproducibility](#reproducibility)).

### The output layer from the data

The input needs no layer of its own — the first layer adapts to the shape of the data — and the
output can follow the data the same way. A model created without an output layer gets
`Dense.FromTargets()`: an ordinary `Dense` whose **number of neurons is the size of one target**
(targets `[n, 10]` → 10 neurons) and whose **activation follows from the loss** — `CrossEntropy`
→ `Softmax`, `MSE` → `Linear`. With a custom loss the activation cannot be inferred, so it has
to be given: `Dense.FromTargets(new Sigmoid())`, or set later with `model.Layers.Output.Activation`.

- The size is known once the model sees targets (`Fit`, `TrainLoop`, `Evaluate`); until then the model cannot predict.
- Targets of another size on a trained model are an error, like a different input; after `RebuildIncompatible()` the output layer is rebuilt for the new size and the hidden layers keep their weights.
- Back to the automatic output after giving a fixed one: `model.Layers.ReplaceOutput(Dense.FromTargets())`.
- For an output `Conv` or `RNN` give the output layer yourself.

Supported optimizers: `SGD(learningRate)`, `Adam(learningRate, beta1, beta2)`, `Momentum(learningRate, momentum)`.
Supported loss functions: `MSE`, `CrossEntropy`.

Both loss functions are **sums over the output values**, not means: `MSE` is `Σ(output − target)²`
and `CrossEntropy` is `−Σ target · ln(output)` — the same as PyTorch with `reduction='sum'`.
The gradient is averaged over the samples of a minibatch, not over the outputs of one sample.

Each model owns its own configuration, so multiple independent models can coexist in the same process.

You can also create custom optimizers or loss functions by inheriting the corresponding base class (for example `Optimizer` or `Loss`) and implementing its abstract members. A custom optimizer's `CreateFresh()` must return a new instance with the same hyperparameters and empty state — every neuron gets its own copy. Override `ExportState()` and `ImportState()` as well if its state should survive saving and loading; without them it is loaded with empty state. Loading builds only the built-in optimizers and losses by name — for a custom one pass an instance: `NeuralNetwork.LoadModel(path, optimizer: new MyOptimizer(…), loss: new MyLoss())`. Custom activations the same way, as a list: `activations: [new MyActivation()]` — each layer gets the instance whose `Name` matches the name in the file. Either way it fails with an `ArgumentException` rather than silently substituting a different function.

Note on `CrossEntropy`: it is intended to be paired with a `Softmax` output layer. It computes the fused softmax + categorical cross-entropy gradient (`output − target`), which is the numerically stable form. Using `CrossEntropy` without a `Softmax` output layer raises an exception.

## Adding layers

Layers are added through the `Layers` property:

```csharp
model.Layers.Add(new Dense(64, new ReLU()));    // hidden layer, 64 neurons, ReLU
model.Layers.Add(new Dense(32, new Sigmoid())); // hidden layer, 32 neurons, sigmoid
```

Or give the model its hidden layers at once, in order from input to output:

```csharp
NeuralNetwork model = new NeuralNetwork(
    [
        new Dense(64, new ReLU()),
        new Dense(32, new Sigmoid()),
    ],
    new Adam(0.001), new CrossEntropy(), seed: 42);   // + outputLayer: … for a fixed output layer
```

Both give the same model — with the same seed bit-for-bit the same weights — and more layers can
still be added to a model created from a list.

The `Layers` API is split into the **hidden layers** and the **output layer**, so it is clear
from every call which of the two it changes (the input needs no layer of its own — the first
layer adapts to the shape of the data):

```csharp
// hidden layers — positions count only the hidden layers, the output layer is never touched
model.Layers.Hidden                         // the hidden layers (Count, [i], foreach)
model.Layers.Hidden.Add(layer)              // after the hidden layers, just before the output layer
model.Layers.Hidden.Insert(position, layer) // 0 … Hidden.Count
model.Layers.Hidden.RemoveAt(position)      // a hidden layer only
model.Layers.Hidden[i] = layer              // replace one hidden layer
model.Layers.Hidden.Clear()                 // all hidden layers; the output layer stays
model.Layers.Hidden.Replace([...])          // new hidden layers; the output layer stays

// the output layer
model.Layers.Output                         // the output layer
model.Layers.ReplaceOutput(layer)           // the only way to change it

// the whole architecture
model.Layers.Layers                         // all layers in order (read-only)
model.Layers.ReplaceAll([...])              // everything at once, the last one is the output layer

model.Layers.Add(layer)                     // shortcut for Hidden.Add
```

Optimizer, loss, seed and datasets stay whatever you replace. Layers whose input does not change
keep their weights (see [Building the model](#building-the-model)). The activation of the output
layer is set on the layer itself: `model.Layers.Output.Activation = new Softmax();`.

Building the model in advance and rebuilding it:

- `SetInputShape(shape)` — build the model now for the given input shape, instead of on the first pass
- `Rebuild()` — throw away the weights of all layers; the model is built again for the next data, whatever their shape
- `RebuildIncompatible()` — let the next data have a different shape: only the layers that no longer fit get new weights, the others keep theirs

Each layer instance can be in one model, at one position. A layer keeps the state of one pass
(its outputs, the inputs of its neurons, the dropout mask, the accumulated gradients), so the same
instance at two positions — or in two models — would share it and the gradients would silently come
out wrong. Adding it again is therefore an error; create a new layer instead — or a copy of one:
`layer.CloneUnbuilt()` gives a new layer with the same description (kind, size, activation)
and no weights. A layer removed from a model (`Hidden.RemoveAt`, `Hidden.Clear`, `ReplaceOutput`, …)
is detached from it and can go into another one.

```csharp
// one architecture, several models (e.g. candidates with different seeds)
Layer[] architecture = [new Dense(64, new ReLU()), new Dense(32, new ReLU())];
var a = new NeuralNetwork(architecture.Select(l => l.CloneUnbuilt()), new Adam(0.001), seed: 1);
var b = new NeuralNetwork(architecture.Select(l => l.CloneUnbuilt()), new Adam(0.001), seed: 2);
```

A built model only takes data of the shape it was built for. Data of a different shape — say
the input got wider — is an error, not a silent re-initialization of the first layer; call
`Rebuild()` or `RebuildIncompatible()` first if that is what you want.

Supported layers:

- `Dense()`
- `RNN()`
- `Conv()`
- `MaxPool()`

If a layer constructor is called without an activation function, ReLU is used (`GeneralNeuralNetworkSettings.DefaultHiddenActivation`) — for the output layer too, so pass the activation explicitly there (for example `Linear` for regression or `Softmax` for classification).

You can also define a custom layer by inheriting one of the abstract classes `Layer`, `NeuronLayer`, or `ParameterlessLayer` and implementing their abstract members. Building is split into `ComputeOutputShape(inputShape)` — a pure function that says what the layer outputs for a given input (and throws if it cannot take it) — and `BuildCore(inputShape, random, optimizer)`, which creates the parameters; a `ParameterlessLayer` only needs the first one.

Available activation functions: `Linear`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax`.

## Regularization

Both techniques are off by default and are configured on `model.Context`.

### L2 weight decay

Adds `λ/2 · Σw²` to the objective, which means `+ λ·w` in the gradient — large weights are
penalised, so the model is pushed toward simpler solutions.

```csharp
model.Context.L2 = 0.001;   // 0 = disabled (default)
```

Details worth knowing:

- It applies to **weights and convolution kernels, never to biases**. A bias does not shape
  the decision boundary, it only shifts it, so shrinking it does not simplify the model.
- It is added to the **already averaged** gradient, so the strength of the regularization
  does not change when you change the minibatch size.
- The loss printed during training does **not** include the `λ/2 · Σw²` term — the same
  convention PyTorch uses for `weight_decay`. What you see is prediction error alone.
- This is classic L2 (folded into the gradient, so with `Adam` it also passes through the
  adaptive scaling). Decoupled weight decay in the style of AdamW is a different thing and
  is not implemented.

### Dropout

During training a fraction of neurons is switched off at random, so the network cannot rely
on any single one and has to build several independent routes to the answer.

```csharp
model.Context.Dropout = 0.5;                        // default for every hidden layer
model.Layers.Add(new Dense(64, new ReLU()));        // inherits 0.5
model.Layers.Add(new Dense(32, new ReLU(), 0.2));   // its own rate wins
model.Layers.Add(new Dense(16, new ReLU(), 0.0));   // explicitly disabled
```

A per-layer value always overrides the global one, including `0.0` to switch it off. The
per-layer rate is also available afterwards as `DropoutRate` (`null` means "inherit").

- **The global rate is never applied to the output layer.** Discarding the network's own
  outputs is not regularization, it is damage, so one global switch must not introduce it
  silently. Setting a rate explicitly on the output layer still works if you really want it.
- **Dropout cannot be used on a `Softmax` layer.** Softmax normalizes over the whole layer, so a
  dropped neuron still affects the other outputs. The global rate skips such a layer; a rate
  set explicitly on it throws a `NotSupportedException` when training starts.
- Dropout is active **only inside `Fit()`** (and therefore inside the training loops).
  `GetResults()` runs without it, so prediction is deterministic — the same input always
  gives the same answer.
- Survivors are scaled by `1/(1-p)` during training ("inverted dropout"), which keeps the
  mean output unchanged and means inference needs no correction at all.
- Switched-off neurons are **skipped, not multiplied by zero**. Their dot products are never
  computed, in the forward or the backward pass. On a 512-512 network, training with
  `dropout: 0.5` takes about 82 % of the time of training without dropout — here dropout
  makes training *faster*, which GPU-based libraries cannot do.
- Currently supported on `Dense` layers only.

Both settings are stored in the saved model, so a model that is loaded and trained further
keeps the regularization it was trained with.

## Reproducibility

Pass a seed to the constructor and two runs of the same program produce bit-identical
results — weight initialization, sample order, dataset shuffling, and dropout masks all draw
from that one generator.

This holds on the same platform (operating system, processor architecture, .NET version). The
weight initialization is the same everywhere, but training may differ in the last bits on another
platform: `Math.Exp` and `Math.Tanh` (Softmax, Sigmoid, Tanh) come from its math library — Linux
x64 differs from macOS and Windows.

```csharp
NeuralNetwork model = new NeuralNetwork(new Dense(3, new Softmax()), new Adam(0.01), new CrossEntropy(), seed: 42);

int? used = model.Context.Seed;   // reads back, and is stored in the saved model
```

Set the seed **in the constructor**. Assigning `Context.Seed` or `Context.Random` after the
generator has already been drawn from throws `InvalidOperationException`: the output layer's
weights are drawn while the model is being assembled, so a seed set later would produce a
model that is only partly reproducible — worse than an obvious error, because it looks like
it worked.

Without a seed the library falls back to a shared global generator
(`GeneralNeuralNetworkSettings.Random`).

## Training the model

Training is driven by the `Train` class. Four levels of control are available, from fully automated to fully manual.

### `TrainLoop()`

The most complete training procedure. It provides:

- Keeping the best-validation model: at the end of training the model holds the weights of the
  epoch with the lowest validation loss, not those of the last epoch
- Optional early stopping (`EarlyStoppingEnabled`, `EarlyStoppingPatience`, `EarlyStoppingMinDelta`)
- Automatic shuffling and splitting of the dataset into training, validation, and test sets
- Progress reporting to the console
- Detection of `NaN` values
- A loss chart over epochs (with `MDNN.Plotting`, see [Plotting](#plotting))

**One epoch = one full pass over the training set.** Each epoch the sample order is
reshuffled and the data is processed in minibatches, with one optimizer step per batch.
So `epochs` counts passes over the data, not optimizer steps — for the latter see
`Train.OptimizerSteps`.

Parameters:

- `Array inputs` (required) — input dataset. Each row is one training sample. A sample
  has at most three dimensions, so the dataset is at most 4D — for images
  `[sample, height, width, channels]` — and at most 5D for sequences
  `[sequence, step, height, width, channels]`.
- `Array targets` (required) — corresponding targets.
- `uint epochs` (required) — number of training epochs.
- `uint miniBatchSize` (optional, default `1`) — minibatch size.
- `bool isSequence` (optional, default `false`) — set to `true` for sequential input data (for example time series). The mode applies to that run only: a model trained on sequences can be trained on ordinary samples again with `false`. Sequences `[sequence, step]` (one feature per step) and samples `[sample]` get a trailing dimension of 1 — the training, validation and test sets alike; your own tensors are not modified.

This overload is a shortcut: it splits the given data by ratio and trains. When you already
have your own split, hand the sets over explicitly and call the data-less overload instead:

```csharp
model.Train.SetDatasets(
    train: new LabeledData(trainX, trainY),
    valid: new LabeledData(validX, validY),
    test:  new LabeledData(testX, testY));   // test is optional

model.Train.TrainLoop(epochs: 50, miniBatchSize: 32);
```

Whatever you leave out is carved out for you:

| Call | Behaviour |
|---|---|
| `SetDatasets(train)` | valid and test are carved from train (0.7 / 0.15 / 0.15) |
| `SetDatasets(train, valid)` | test is carved from valid; train stays whole |
| `SetDatasets(train, null, test)` | valid is carved from train; the test set is never touched |
| `SetDatasets(train, valid, test)` | nothing is carved |

The test set is never carved from — it is the final unbiased estimate. Setting
`TestAfterTraining = false` also stops a test set from being carved out of your
validation set, so the validation set stays whole.

### `SimpleTrainLoop()`

A simplified training loop with console reporting and `NaN` detection, without the dataset splitting, validation and plotting of `TrainLoop()`. With `AutoSave` on, it writes the model to disk whenever the training loss reaches a new minimum; the model in memory stays at the last epoch.

Parameters:

- `double[][] inputs` (required)
- `double[][] targets` (required)
- `uint epochs` (required)
- `uint miniBatchSize` (optional, default `1`)

### Parallel training (`Workers`)

`TrainLoop()` and `SimpleTrainLoop()` can split each minibatch across several threads:

```csharp
model.Train.Workers = 4;                      // default 1 = sequential
model.Train.TrainLoop(inputs, outputs, 20, 64);
```

Each thread gets its own replica of the model, computes its share of the batch, and the
gradients are summed into the model before the optimizer step — the same mathematics as
sequential training, only the order of the floating-point additions differs. Replicas share
the weights with the model (they only read them during a batch), so nothing is copied between
batches except biases.

Things to know:

- Only work **inside** a batch is divided. With the default batch size of `1` nothing gets
  faster, and more workers than samples in a batch add nothing. Measured on a 10-core Apple
  Silicon machine (4 performance cores), one epoch: an MLP 784-128-10 trains 1.9× faster
  with 4 workers at batch 32 and 2.6× at batch 128; a small CNN 3.1× at batch 32. Larger
  batches scale better — the gradients of the replicas are summed once per batch, and with
  small batches that sum is a noticeable share of the work.
- **Reproducibility:** the same seed and the same `Workers` give a bit-identical result on the
  same platform, however the threads are scheduled (see [Reproducibility](#reproducibility)). Compared with `Workers = 1` the result differs by rounding, and with dropout also
  by the masks drawn — each replica has its own random generator derived from the model's seed.
- A custom layer cannot be trained in parallel yet, and an `RNN` only in sequence mode
  (`isSequence: true`; outside it the hidden state flows from one sample to the next). Both
  throw a `NotSupportedException` instead of silently training differently.
- **Validation and testing run in parallel too** — the validation pass between epochs,
  `Evaluate()` and the final test of `TrainLoop()`. These are forward passes only:
  the outputs are computed in parallel and the loss and score are then summed in sample order,
  so they are **bit-identical** to `Workers = 1`, and so are the choice of the best model and
  early stopping. Measured: about 3× with 4 workers, up to 4–4.5× with 10.
- A hand-written loop with `Fit()` and `UpdateParams()` always runs sequentially.

### `Fit()` and `UpdateParams()`

An intermediate approach that lets you write your own training loop. `Fit()` runs the forward pass and backpropagation but accumulates gradients instead of applying them; `UpdateParams()` applies the accumulated gradients. Calling them one after another is equivalent to single-sample training; accumulating several `Fit()` calls before one `UpdateParams()` is equivalent to minibatch training.

```csharp
double[][] inputsDataset = { /* input data */ };
double[][] currentOutputDataset = { /* targets */ };

NeuralNetwork model = new NeuralNetwork(new Dense(3), new Adam(0.001), seed: 42);
// Dense(3) has three output neurons, so each target must hold three values — the number of targets has to match the number of neurons in the output layer.

int numberOfEpochs = 50;
int miniBatchSize = 16;

Random rnd = new Random(42);
int[] order = Enumerable.Range(0, inputsDataset.Length).ToArray();

for (int epoch = 0; epoch < numberOfEpochs; epoch++)
{
    // reshuffle once per epoch, then walk the whole set — the same thing TrainLoop does
    for (int i = order.Length - 1; i > 0; i--)
    {
        int j = rnd.Next(i + 1);
        (order[i], order[j]) = (order[j], order[i]);
    }

    for (int start = 0; start < order.Length; start += miniBatchSize)
    {
        int end = Math.Min(start + miniBatchSize, order.Length);

        for (int k = start; k < end; k++)
        {
            int num = order[k];
            model.Train.Fit(new Tensor(inputsDataset[num]), new Tensor(currentOutputDataset[num]));
        }

        model.Train.UpdateParams();   // one optimizer step per batch
    }
}
```

Note that a hand-written loop has no epochs of its own: `Train.CurrentEpoch` stays `0` and
only `Train.OptimizerSteps` advances.

### `FeedForward()` and `BackPropagation()`

The most granular approach, splitting `Fit()` into a separate forward pass (`FeedForward()`)
and backpropagation (`BackPropagation(target)`). This gives full control over the individual
training steps, which is useful for research or advanced optimization. After backpropagation,
call `UpdateParams()` to apply the changes.

```csharp
model.Train.FeedForward(new Tensor(sample));
model.Train.BackPropagation(new Tensor(target));   // accumulates, does not apply
model.Train.UpdateParams();                        // one optimizer step
```

These two are exactly the two halves of `Fit()`, and that is a guarantee, not a coincidence:
`Train.FeedForward()` switches the model into training mode for the duration of the pass, so
dropout behaves the same as it does inside `Fit()`. (Use `model.GetResults()` when you want a
prediction — that one deliberately leaves dropout off, so the same input always gives the same
answer.)

## Saving and loading models

After training, a model can be saved to JSON and later loaded for inference. No retraining is required to use a saved model.

```csharp
model.SaveAsJson("save"); // writes save.json

NeuralNetwork loaded = NeuralNetwork.LoadModel("save.json");   // "save" works too — the extension is optional
Tensor result = loaded.GetResults(new Tensor(inputsDataset[0]));   // one sample
```

The file carries a `FormatVersion`, the seed the model was created with, the time it was
saved, and a SHA-256 checksum of the model data:

```json
{
  "FormatVersion": 1,
  "Checksum": "sha256:7a54f121...",
  "Model": { "Seed": 42, "SavedAtUtc": "2026-08-11T11:08:52Z", ... }
}
```

A mismatched checksum raises `ModelFileCorruptedException`. Note what that does and does not
prove: it detects a **damaged or accidentally edited** file, not a deliberately altered one —
anyone who edits the file can recompute the hash. Files written by older versions (no
`FormatVersion`) still load, without verification.

`LoadModel(path, seed)` lets you set the seed for continued training; without it the seed
stored in the file is restored.

**Optimizer state is saved too**, so training can be interrupted and resumed seamlessly: the
moments and step count of `Adam` and the velocity of `Momentum` are stored with every neuron
and `Conv` layer. Training N steps, saving, loading and training M more gives a bit-identical
result to N + M steps without the interruption. (Without the state, `Adam` would start over
with zeroed moments, and its first steps after loading would be as large as at the very start
of training.) The state makes the file roughly 3–4× larger; for a model used only for prediction:

```csharp
model.SaveAsJson("model", includeOptimizerState: false);
```

Files without the state (older ones, or saved this way) load with an empty optimizer state,
and files with it can still be read by older versions of the library, which ignore it.

To continue training with different hyperparameters — say a lower learning rate — pass the
optimizer to `LoadModel`; it has to be the same kind as in the file, and the saved state is
loaded into it:

```csharp
NeuralNetwork model = NeuralNetwork.LoadModel("model", optimizer: new Adam(0.0001));
```

The best model restored at the end of `TrainLoop()` keeps the optimizer state of the epoch it
comes from, so training can carry on from it directly.

### Copying a model

`Clone()` gives an independent copy of a model — the same weights, optimizer state, optimizer,
loss and seed. Training the copy does not change the original:

```csharp
NeuralNetwork candidate = best.Clone();
candidate.Train.TrainLoop(inputs, targets, 5, 32);   // best stays as it was
```

The copy is what `SaveAsJson` + `LoadModel` would give, without a file — and it also works for what
a file cannot hold: custom activations, optimizers and losses (the copy uses the same activation
instances and fresh instances of the optimizer and loss), and a model that is not built yet (its
layers are copied as descriptions). The datasets and the other training settings of `Train` are not
copied, and recurrent layers start a new sequence. A custom layer can be copied when it overrides
`CloneUnbuilt()`.

With a seed, the copy's random generator starts from the seed again, as after loading. A model with a
seed that is only *partly* built — say `SetInputShape` built the hidden layers and the output layer
waits for the targets — therefore cannot be copied: the copy would draw its remaining layers from the
same numbers as its first ones. Copy it before it is built, or once it is built completely.

## Supporting utilities

### Tensor

`Tensor` is the universal data type for multidimensional arrays. It holds the values as a flat
row-major array (`Data`) and the dimensions (`Shape`).

`new Tensor(array)` accepts any regular `double`, `int` or `float` array — one-dimensional, multidimensional (`double[,,]`) or jagged (`double[][][]`); `int`/`float` are converted to `double` and a ragged array is rejected. `new Tensor(data, shape)` wraps a flat array without copying it.

- `Reshape(int[] newShape)` — change the shape, keeping the data
- `GetSubTensor(i)` / `GetSubTensor(i, j)` — one sample (or one step of a sequence) as a new tensor
- `Slice(start, length)` — a range of samples
- `ToArray()` — the data as a regular .NET array of the tensor's shape (`double[]`, `double[,]`, …)

### Console output

The static `ConsoleController` class handles console output (`model.Info()` calls the first one):

- `ShowModelInfo()` — prints detailed information about the model
- `ShowEpochInfo()` — prints information about the current epoch during training
- `ShowScore()` / `ShowDatasetScores()` — prints the model's accuracy
- `ShowError()` — prints error messages

The training loops print through it unless you turn it off: `Train.ShowModelInfo`,
`Train.ConsoleReportCount` (how many epoch reports per run).

### NetworkContext

Each model owns a `NetworkContext` (`model.Context`) that holds its runtime configuration. Because this state is per-model, two models in the same process do not interfere with each other.

| Member | Meaning |
|---|---|
| `Loss`, `Optimizer` | the loss function and optimizer for this model. Assigning a different optimizer later reaches every layer — each gets a fresh copy with empty state |
| `Seed`, `Random` | the model's own random generator — see [Reproducibility](#reproducibility) |
| `L2` | L2 weight decay coefficient, `0` = off |
| `Dropout` | default dropout rate for hidden layers, `0` = off |
| `IsTraining` | is a training pass running? Switched on by `Fit()` for the duration of its forward pass; this is what turns dropout on and off |
| `InputShape` | shape of the input the model is built for, `null` until it is built; read-only (see [Building the model](#building-the-model)) |
| `SequenceTrain` | sequential (time-series) training mode |

`GeneralNeuralNetworkSettings` holds only process-wide fallbacks, used where no model is involved: the default activation of a layer constructed without one (`DefaultHiddenActivation`), the optimizer of a standalone layer (`DefaultOptimizer`) and the shared random generator of models without a seed (`Random`, by default the thread-safe `Random.Shared`; if you replace it and use models without a seed from several threads, the replacement must be thread-safe too).

### Plotting

Charts of training and validation loss over epochs live in the separate `MDNN.Plotting`
library, so the core library does not depend on ScottPlot. Plug it in once per model:

```csharp
using MDNN;   // GraphPlotter is in the MDNN.Plotting package, same namespace

model.Train.UseLossChart();   // TrainLoop then saves loss.png at the end
```

The chart is saved as `loss.png` in the working directory, at the end of `TrainLoop()` and when
training diverges. It makes overfitting or undertraining easy to spot. `ShowLossChart = false`
switches it off again. Without `UseLossChart()` no chart is drawn — the core library only
offers the hook `Train.LossChart(epochs, trainLoss, validLoss)`, which you can also point at your
own plotting code.

## How it works internally

This section describes what happens under the hood. It is not required reading to use the library, but it explains the design and is useful when extending it.

### Object model

```
NeuralNetwork (model)
├── NetworkContext        per-model runtime config (loss, optimizer, input shape, flags)
├── LayerManager (Layers) ordered list of layers + lazy shape inference
│   └── Layer             Dense · Conv · MaxPool · RNN
│       └── Neuron        weights + bias + its own optimizer   (Dense, RNN)
└── Train                 training loops and the forward/backward entry points
```

- `NeuralNetwork` is the top-level object. It owns a `NetworkContext`, a `LayerManager` (exposed as `model.Layers`), and a `Train` helper (`model.Train`).
- `Layer` is the abstract base for every layer type. `Dense` and `RNN` are built from `Neuron` objects (they extend `NeuronLayer`); `Conv` holds kernels and biases directly; `MaxPool` has no trainable parameters and only records which positions were selected.
- A `Neuron` holds its weights, bias, accumulated gradients, and its **own** optimizer instance.
- `Tensor` is the data carrier passed between layers (a flat `Data` array plus a `Shape`).
- `NetworkContext` (`model.Context`) holds the per-model state. Because this state is not global, two models in the same process are fully independent.

Every neuron can be inspected, which is handy when learning how the network computes. After a
pass through the model each neuron also holds what it saw and produced on that pass:

```csharp
foreach (Layer layer in model.Layers.Layers)
{
    if (layer is NeuronLayer byNeurons)   // Dense, RNN
    {
        for (int i = 0; i < byNeurons.Neurons.Count; i++)
        {
            Neuron n = byNeurons.Neurons[i];
            Console.WriteLine($"{layer.Name} #{i}: bias {n.Bias}, weights [{string.Join(", ", n.Weights)}]");
            Console.WriteLine($"   input [{string.Join(", ", n.Inputs)}] -> w·x+b = {n.RawOutput} " +
                              $"-> {n.Activation.Name} -> {n.Output}");
        }
    }
}
```

The state is read-only from outside (`Output`, `RawOutput`, `Inputs`, `Activation`,
`Optimizer`); only the library writes to it, so it cannot be changed out of step with training
by accident. `Weights` returns the weight array itself.

### Building the model

A layer you construct is only a **description** — `new Dense(64, new ReLU())` knows it will have
64 neurons (`NeuronCount`), but it has no weights yet (`IsBuilt` is false, `Neurons` is empty,
`InputShape` is `null`), because it does not know its input. The model **builds** the layers
once the shape of the data is known: on the first pass, or earlier via
`model.Layers.SetInputShape(new[] { … })`. Building has two steps:

1. The whole chain is **planned**: for every layer, left to right, `ComputeOutputShape()` derives
   its output shape from its input shape, without changing anything. A layer that cannot take its
   input (a kernel that does not fit, an unsupported rank) throws here — before anything is drawn,
   so the model never ends up half built.
2. The layers are **built** in one left-to-right pass: buffers are allocated and the parameters
   randomly initialized. `Context.InputShape` then holds the shape the model is built for.

Because parameters are drawn in architecture order, two models with the same seed and the same
architecture get the same weights no matter whether they were assembled from a list, with `Add()`
or with `Hidden.Insert()`.

Changing the structure of a built model (adding, removing or replacing layers) turns the layers
whose input the change shifts back into descriptions — typically the layer right after the inserted
or removed one; they are built again on the next pass, the others keep their weights. A loaded model is built
straight away; restoring the best model at the end of `TrainLoop` (and `LoadWeightsInPlace` with a
file of the same architecture) copies the parameters into the existing layers, so references you
hold to them stay valid.

### Forward pass

`model.GetResults(input)` threads a `Tensor` through the layers in order, calling each layer's `FeedForward()`. A `Dense` layer computes `w · x + b` per neuron followed by the activation; layer-wide activations such as `Softmax` are applied across the whole layer at once.

### Backward pass

Backpropagation is driven by `Gradient.RunBackward(target, model)` and every layer exposes a
single entry point:

```csharp
Tensor Backward(Tensor gradOutput, bool preActivation = false, bool computeInputGradient = true)
```

It takes `∂L/∂output` for that layer, accumulates the gradients of **its own** parameters, and
returns `∂L/∂input` — which is `∂L/∂output` for the layer below. One walk down the stack, one
method per layer.

Two consequences are worth spelling out, because they are what this shape buys:

- **A layer never reaches into its neighbour.** Each one propagates the gradient through its
  own weights, so `Conv` and `MaxPool` no longer need a special branch for "the next layer is
  `Dense`" (they used to read that layer's weight matrix and remap flat indices by hand).
- **No hidden state between calls.** There is no separate "seed the output layer" hook and no
  field carrying a value from one backward method to the next.

`preActivation` says that `gradOutput` is already `∂L/∂z`, so the activation derivative is
skipped. The only case is the fused softmax + cross-entropy below, where the softmax belongs
to the loss rather than to the layer — exactly as `CrossEntropyLoss` in PyTorch contains
log-softmax.

`computeInputGradient: false` means nobody needs `∂L/∂input`, so it is not computed. It is used
for the first layer of the model — there is nothing below it — and for `Conv` it skips the most
expensive operation of the backward pass.

Each layer applies the activation derivative according to its own convention: `Conv` does,
`RNN` does not (its RTRL sensitivities already contain it).

Gradients are **accumulated, not applied**. `UpdateParams()` divides the accumulated gradients by the number of samples seen and hands them to the optimizer. This is why several `Fit()` calls followed by one `UpdateParams()` are equivalent to one minibatch of that size.

### Softmax + cross-entropy fusion

When the loss is `CrossEntropy` (which reports `RequiresSoftmax`) and the output layer uses `Softmax`, the output gradient is computed directly as `output − target`. This is the fused, numerically stable form: the softmax Jacobian is skipped and the activation derivative is deliberately *not* multiplied in, which would otherwise apply it twice. Using `CrossEntropy` without a `Softmax` output layer raises an exception.

### Optimizers

Each `Neuron` (and each `Conv` layer) owns its own optimizer instance, cloned from the one in the model's `NetworkContext`. Optimizer state is therefore per-parameter and per-model — for example `Adam` keeps first/second-moment estimates with bias correction for every individual weight. The optimizer's `Update(value, gradient, index)` returns the new parameter value. Before each update pass the layer calls `EnsureCapacity(parameterCount)`, so a stateful optimizer allocates its per-parameter state once, at the exact size, instead of growing it one weight at a time; the base implementation does nothing.

### Recurrent layers (RTRL)

**The recurrence is diagonal.** Each neuron receives only *its own* previous output as an
extra input — there is no hidden-to-hidden weight matrix, so neurons do not mix across
timesteps. This is the structure known as an *independently recurrent* network (IndRNN),
not the textbook `h(t) = f(W·x(t) + U·h(t−1))`. If you are expecting a fully connected
recurrent layer, this is the difference to be aware of.

That structure is what makes the training method practical. `RNN` layers train with
**Real-Time Recurrent Learning** rather than backpropagation-through-time. Instead of
unrolling the sequence, the layer carries forward-in-time sensitivities (`∂h/∂weight` and
`∂h/∂bias`) that are advanced at every timestep inside `FeedForward()`. During
backpropagation the incoming error is multiplied by those stored sensitivities. Call
`model.ResetSequence()` at the start of each sequence to zero the hidden state and the
sensitivities.

For diagonal recurrence RTRL is **exact** and its cost is linear in the number of weights.
With a full hidden-to-hidden matrix it would need `∂h_i/∂w_jk` for every pair, which grows
as `n³` and stops being practical past a few dozen neurons — that is the point at which
backpropagation-through-time becomes the right tool instead.

Two consequences worth knowing:

- Gradients flowing into layers placed *before* a recurrent layer remain approximate: the
  contribution that travels back through time is not accounted for.
- There are no gated units (LSTM/GRU); those need backpropagation-through-time.

### Weight initialization

Weights of `Dense` and `RNN` neurons and `Conv` kernels are initialized with a He-style uniform scheme — `U(−1, 1) · sqrt(6 / fan_in)`, where `fan_in` is the number of inputs of a neuron (for `Conv`, kernel height × width × input channels) — and biases start at zero.

### Correctness: gradient checking and parity with PyTorch

Correctness is checked from two independent directions, because each catches what the other
cannot.

**Numerical gradient checking** validates the entire backward pass: every layer's analytic
gradients are compared against central-difference estimates. This catches any change that
breaks the math, and acts as a regression guard.

It has one blind spot, though. A gradient check compares the backward pass against the
numerical derivative of *its own* forward pass — so if the forward pass follows a different
convention than intended (a different padding rule, a flipped kernel, a different loss
scaling), the check still passes and the discrepancy stays invisible.

**Parity tests against PyTorch** close that gap by supplying an external reference. The same
computation is set up in PyTorch with bit-identical weights and inputs, and every number is
compared element by element: layer outputs, loss values, weight and bias gradients, the
gradient with respect to the input, and optimizer steps. Agreement is on the order of
`1e-15`, i.e. at the limit of `double` precision.

The reference values are generated by `tools/torch_fixtures/generate_fixtures.py` and
committed as JSON, so running the test suite does not require Python.

## Tests

The repository includes an xUnit test project (`MDNN.Tests`) — over 300 tests, run in CI on
both Linux and Windows. Run them with:

```
dotnet test
```

What they cover:

- **Numerical gradient checks** for every layer, including the regularization paths
- **Parity tests against PyTorch** (see [above](#correctness-gradient-checking-and-parity-with-pytorch)) — layer outputs, gradients, and optimizer steps compared against an external reference
- Unit tests for the activation, loss, and optimizer implementations
- Save/load round-trips, including what a saved model must preserve
- Parallel training against sequential training, for every layer type
- End-to-end training smoke tests

The gradient checks act as a regression guard: any change that breaks the underlying math is
caught automatically.
