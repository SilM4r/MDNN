# Changelog

## 3.0.0

Layers are now built from their description once the model knows the shape of the data, the model
can create its output layer from the targets, and models and layers can be copied. Several silent
failures became exceptions with an explanation. Models saved by 2.0.0 load and give the same results
(checked by the tests to within the rounding of the platform's math library).

### Upgrading from 2.0.0

| 2.0.0 | 3.0.0 |
|---|---|
| `model.Layers.Insert(i, layer)` | `model.Layers.Hidden.Insert(i, layer)` — the position counts only hidden layers |
| `model.Layers.RemoveAt(i)` | `model.Layers.Hidden.RemoveAt(i)`; the output layer is changed with `ReplaceOutput` |
| `model.Layers.Clear(outputLayer)` | `model.Layers.Hidden.Clear()` + `model.Layers.ReplaceOutput(outputLayer)`, or `model.Layers.ReplaceAll([...])` |
| `model.Layers.SetOutputActivation(a)` | `model.Layers.Output.Activation = a` |
| `layer.IsMaterialized` | `layer.IsBuilt` |
| `layer.Build(outputSize, inputShape)` | `layer.Build(inputShape)` |
| `model.Context.InputShape = …` | `model.Layers.SetInputShape(…)` (`Context.InputShape` is read-only) |
| custom layer: `WireShapes`, `MaterializeParameters`, `IsMaterialized` | override `ComputeOutputShape` (and `BuildCore` if it has parameters); `CloneUnbuilt` to make it copyable |
| `Context.SequenceTrain = true` before `TrainLoop` | `TrainLoop(…, isSequence: true)` — it sets the mode for every run |

`new NeuralNetwork(outputLayer, …)` with `model.Layers.Add(…)` works as before and, with the same
seed, gives bit-for-bit the same weights.

### Behavior changes

- A layer is a **description** until the model is built: `InputShape` and `OutputShape` are `null` and
  `Neurons` is empty. Previously it held placeholder neurons with zero weights.
- Data of a different shape on a built model throws (previously the first layer was silently
  re-initialized). To change the shape on purpose: `model.Layers.Rebuild()` (new weights everywhere) or
  `model.Layers.RebuildIncompatible()` (new weights only for the layers that no longer fit).
- Saving a model that is not built throws.
- One layer instance can be in one model, at one position; adding it again throws. (A shared instance
  shares the state of a pass — measured: the gradient came out with the opposite sign.)
- `GeneralNeuralNetworkSettings.Random` defaults to `Random.Shared` (thread-safe).
- Every dataset of a `TrainLoop` run (training, validation, test) is shaped the same way, and the
  caller's tensors are no longer reshaped in place.

### New

- **The output layer from the data.** Without an output layer, the model gets `Dense.FromTargets()`: its
  size comes from the targets, its activation from the loss (`CrossEntropy` → `Softmax`, `MSE` → `Linear`).
- **Layers as a list:** `new NeuralNetwork([hidden layers], optimizer, loss, seed, outputLayer: …)`,
  `NeuralNetwork.WithAllLayers([all layers])`, `model.Layers.ReplaceAll([...])`.
- **Hidden layers and the output layer separately:** `model.Layers.Hidden` (`Add`, `Insert`, `RemoveAt`,
  `Clear`, `Replace`, `Hidden[i] = layer`), `model.Layers.Output`, `model.Layers.ReplaceOutput(layer)`.
- **Copies:** `model.Clone()` (an independent copy with weights and optimizer state; works for custom
  activations and for models that are not built yet) and `layer.CloneUnbuilt()` (the same description,
  no weights — for the same architecture in several models).
- **Custom activations load from a file:** `NeuralNetwork.LoadModel(path, activations: [new MyActivation()])`.
- `model.Layers.Rebuild()`, `model.Layers.RebuildIncompatible()`, `layer.IsBuilt`.

### Fixed

- `TrainLoop` with a custom activation ran the whole training and then crashed while restoring the best model.
- After `TrainLoop`, references to the model's layers pointed outside the model (to the weights of the last epoch).
- A shorter or longer input to a built `Dense` used part of the weights or threw `IndexOutOfRangeException`.
- `SimpleTrainLoop` on wider data silently re-initialized the first layer.
- A layer added to a trained model, trained with `Workers > 1`, lost the training.
- A damaged file in `LoadWeightsInPlace` left the model half loaded.
- Sequences `[n, steps]` with an explicit validation set crashed at the first validation.
- `isSequence: true` kept the model in sequence mode for good.
- A layer inserted into a model (built beforehand, or moved from another model) trained with a foreign optimizer.
- Damaged neurons in a model file threw `NullReferenceException` instead of `ModelFileCorruptedException`.
