
using MDNN.Serialization;
using MDNN.Activations;
using MDNN.Losses;
using MDNN.Optimizers;
using MDNN.Layers;

namespace MDNN
{

    /// <summary>
    /// A feed-forward neural network model: its layers, training settings and save/load.
    /// </summary>
    public class NeuralNetwork
    {
        private Train train;
        private LayerManager layerManager;
        private NetworkContext context = new();
        /// <summary>
        /// Free-form note stored with the model file.
        /// </summary>
        public string Note { get; set; }
        /// <summary>
        /// The model's configuration (loss, optimizer, random source, regularization).
        /// </summary>
        public NetworkContext Context => context;
        // Computed from the current layers every time — previously it was cached and
        // Add/Insert/RemoveAt did not invalidate the cache, so a file saved after Info() and a
        // subsequent Add() carried a stale schema.
        /// <summary>
        /// Layer names in order, e.g. <c>"[Dense,Dense]"</c>.
        /// </summary>
        public string Schema => $"[{string.Join(",", layerManager.Layers.Select(layer => layer.Name))}]";
        /// <summary>
        /// Training settings, datasets and training loops of this model.
        /// </summary>
        public Train Train
        {
            get { return train; }
        }
        /// <summary>
        /// The model's layers.
        /// </summary>
        public LayerManager Layers
        {
            get { return layerManager; }
        }
        /// <summary>
        /// The loss function (shortcut for <c>Context.Loss</c>).
        /// </summary>
        public Loss Loss
        {
            get { return context.Loss; }
        }
        /// <summary>
        /// The optimizer (shortcut for <c>Context.Optimizer</c>).
        /// </summary>
        public Optimizer Optimizer
        {
            get { return context.Optimizer; }
        }
        private NeuralNetwork(NetworkSaveLoadManager loadModel, int? seed = null, Optimizer? optimizer = null, Loss? loss = null,
                              IReadOnlyList<ActivationFunction>? activations = null)
        {
            // Weights come from the file, so the seed does not affect initialization — but it does
            // affect dataset shuffling and sample selection, which matters when continuing training.
            //
            // An explicitly passed seed wins; otherwise the one from the file is used (saved since
            // format v1), so a loaded model knows how it was created. If the file has no seed (old
            // format), it stays null.
            int? effectiveSeed = seed ?? loadModel.Seed;

            if (effectiveSeed != null)
            {
                context.Seed = effectiveSeed;
            }

            // Regularization is part of the training recipe — without restoring it, continued
            // training of a loaded model would silently run without it. Old format lacks the keys → 0 = off.
            context.L2 = loadModel.L2;
            context.Dropout = loadModel.Dropout;

            // Built-in ones are constructed from the file; custom or overriding ones come from the caller.
            context.Optimizer = Optimizer.ResolveForLoad(loadModel.Optimizer, optimizer, ownWins: true);

            layerManager = new LayerManager(loadModel.Layers, context, activations);
            train = new Train(this, loadModel.Current_epoch, loadModel.Target_epoch, loadModel.Mini_batch);
            context.Loss = Loss.ResolveForLoad(loadModel.Loss_functions, loss, ownWins: true);
            Note = loadModel.Note;
        }
        /// <summary>
        /// Creates a model without layers yet: hidden layers are added via <see cref="Layers"/>, and the
        /// output layer is created from the data — its size from the targets, its activation from the loss
        /// (see <see cref="Dense.FromTargets"/>).
        /// </summary>
        /// <example>
        /// <code>
        /// var model = new NeuralNetwork(new Adam(0.001), new CrossEntropy(), seed: 42);
        /// model.Layers.Add(new Dense(64, new ReLU()));
        /// </code>
        /// </example>
        /// <param name="optimizer">Optimizer; defaults to SGD.</param>
        /// <param name="loss">Loss function; defaults to MSE.</param>
        /// <param name="seed">
        /// Seed for reproducibility. Affects weight initialization, dataset shuffling and sample selection —
        /// everything random the model does. Two models with the same seed, architecture and data give
        /// bit-identical results on the same platform. Without a seed the shared global generator is used.
        /// </param>
        public NeuralNetwork(Optimizer? optimizer = null, Loss? loss = null, int? seed = null)
            : this(Array.Empty<Layer>(), optimizer, loss, seed)
        {
        }

        /// <summary>
        /// Creates a model with the given output layer; hidden layers are added via <see cref="Layers"/>.
        /// </summary>
        /// <param name="outputLayer">The output layer.</param>
        /// <param name="optimizer">Optimizer; defaults to SGD.</param>
        /// <param name="loss">Loss function; defaults to MSE.</param>
        /// <param name="seed">Seed for reproducibility — see <see cref="NeuralNetwork(Optimizer?, Loss?, int?)"/>.</param>
        public NeuralNetwork(Layer outputLayer, Optimizer? optimizer = null, Loss? loss = null, int? seed = null)
            : this(Array.Empty<Layer>(), optimizer, loss, seed,
                   outputLayer ?? throw new ArgumentNullException(nameof(outputLayer)))
        {
        }

        /// <summary>
        /// Creates a model with the given HIDDEN layers, in order from input to output. The output layer is
        /// <paramref name="outputLayer"/>, or — when not given — created from the data (its size from the
        /// targets, its activation from the loss; see <see cref="Dense.FromTargets"/>).
        /// </summary>
        /// <example>
        /// <code>
        /// // the output layer from the data
        /// var model = new NeuralNetwork([new Dense(64, new ReLU())], new Adam(0.001), new CrossEntropy(), seed: 42);
        ///
        /// // the output layer given
        /// var model = new NeuralNetwork([new Dense(64, new ReLU())], new Adam(0.001), new CrossEntropy(), seed: 42,
        ///                               outputLayer: new Dense(10, new Softmax()));
        /// </code>
        /// </example>
        /// <remarks>
        /// The list holds ONLY hidden layers, whether or not <paramref name="outputLayer"/> is given — one meaning
        /// for one parameter. (Were the last layer of the list the output layer whenever no output layer is given,
        /// adding <c>outputLayer:</c> to an existing call would silently turn the old output layer into a hidden one.)
        /// To give the whole architecture in one list, with the output layer last, use <c>model.Layers.ReplaceAll</c>.
        /// </remarks>
        /// <param name="hiddenLayers">The hidden layers; may be empty. Each instance may appear only once.</param>
        /// <param name="optimizer">Optimizer; defaults to SGD.</param>
        /// <param name="loss">Loss function; defaults to MSE.</param>
        /// <param name="seed">Seed for reproducibility — see <see cref="NeuralNetwork(Optimizer?, Loss?, int?)"/>.</param>
        /// <param name="outputLayer">The output layer; <c>null</c> = created from the data.</param>
        /// <exception cref="ArgumentException">The list contains null, or a layer instance twice or from another model.</exception>
        public NeuralNetwork(IEnumerable<Layer> hiddenLayers, Optimizer? optimizer = null, Loss? loss = null,
                             int? seed = null, Layer? outputLayer = null)
        {
            ArgumentNullException.ThrowIfNull(hiddenLayers);

            if (optimizer != null)
            {
                context.Optimizer = optimizer;
            }

            if (loss != null)
            {
                context.Loss = loss;
            }

            if (seed != null)
            {
                context.Seed = seed;
            }

            layerManager = new LayerManager(hiddenLayers.Append(outputLayer ?? Dense.FromTargets()), context);

            train = new Train(this);
            Note = "";
        }
        /// <summary>
        /// Creates a model from ALL its layers in one list, in order from input to output; the last one is
        /// the output layer.
        /// </summary>
        /// <example>
        /// <code>
        /// var model = NeuralNetwork.WithAllLayers(
        ///     [new Dense(64, new ReLU()), new Dense(10, new Softmax())],
        ///     new Adam(0.001), new CrossEntropy(), seed: 42);
        /// </code>
        /// </example>
        /// <remarks>
        /// A shortcut for the constructor with <c>hiddenLayers</c> and <c>outputLayer</c> — the same model, with
        /// the same seed bit-for-bit the same weights. Not a constructor because its list would be
        /// indistinguishable from the constructor's list of hidden layers. The counterpart for an existing
        /// model is <c>model.Layers.ReplaceAll([...])</c>. The last layer may be <see cref="Dense.FromTargets"/>.
        /// </remarks>
        /// <param name="layers">All layers, the last one is the output layer. Each instance may appear only once.</param>
        /// <param name="optimizer">Optimizer; defaults to SGD.</param>
        /// <param name="loss">Loss function; defaults to MSE.</param>
        /// <param name="seed">Seed for reproducibility — see <see cref="NeuralNetwork(Optimizer?, Loss?, int?)"/>.</param>
        /// <exception cref="ArgumentException">The list is empty, contains null, or a layer instance twice or from another model.</exception>
        public static NeuralNetwork WithAllLayers(IEnumerable<Layer> layers, Optimizer? optimizer = null, Loss? loss = null, int? seed = null)
        {
            ArgumentNullException.ThrowIfNull(layers);

            List<Layer> all = layers.ToList();
            if (all.Count == 0)
            {
                throw new ArgumentException("The list of layers is empty — a model needs at least its output layer.", nameof(layers));
            }

            // checked here: a null passed on as `outputLayer` would silently mean "the output layer from the data"
            Layer output = all[^1] ?? throw new ArgumentException($"Layer {all.Count} in the list (the output layer) is null.", nameof(layers));

            return new NeuralNetwork(all.Take(all.Count - 1), optimizer, loss, seed, output);
        }

        /// <summary>
        /// Runs a forward pass and returns the network's output for <paramref name="inputs"/>.
        /// </summary>
        public Tensor GetResults(Tensor inputs)
        {
            // Building (and the check that the data fit the built model) lives in ONE place,
            // LayerManager.EnsureBuilt. Asked only when something is missing — a built model goes
            // straight to the forward pass, where every layer checks its own input.
            if (layerManager.NeedsBuild)
            {
                layerManager.EnsureBuilt(inputs.Shape);
            }

            Tensor values = inputs;

            foreach (Layer layer in layerManager.Layers)
            {
                values = layer.FeedForward(values);
            }

            return values;
        }

        /// <summary>
        /// Resets the hidden state of all recurrent (RNN) layers.
        /// </summary>
        public void ResetSequence()
        {
            foreach (Layer layer in Layers.Layers)
            {
                if (layer is RNN)
                {
                    RNN rnn = (RNN)layer;
                    rnn.ResetSequence();
                }
            }
        }
        /// <summary>
        /// Saves the model to a JSON file.
        /// </summary>
        /// <param name="fileName">Target file path.</param>
        /// <param name="includeOptimizerState">
        /// Also save the optimizer state (Adam's moments and step) so training can resume seamlessly.
        /// With Adam this makes the file roughly 3–4× larger; for a prediction-only model pass false.
        /// </param>
        public void SaveAsJson(string fileName, bool includeOptimizerState = true)
        {
            NetworkSaveLoadManager NSLM = new NetworkSaveLoadManager(this, includeOptimizerState);
            NSLM.Save(fileName);
        }

        /// <summary>
        /// Loads a model saved with <see cref="SaveAsJson"/>.
        /// </summary>
        /// <param name="path">Path to the model file.</param>
        /// <param name="seed">Seed for shuffling/sampling; defaults to the seed stored in the file.</param>
        /// <param name="optimizer">
        /// Own instance for a model saved with a custom optimizer (loading cannot construct it by name);
        /// must have the same name as in the file. Can also override a built-in one, e.g. Adam with a lower
        /// learning rate for fine-tuning; the saved optimizer state is loaded into the passed instance.
        /// </param>
        /// <param name="loss">Own instance for a model saved with a custom loss; must have the same name as in the file.</param>
        /// <param name="activations">
        /// Instances of the custom activations the model uses — the file only has their names, and loading
        /// can create only the built-in ones by name. Each layer gets the instance whose <c>Name</c> matches
        /// (one instance can serve several layers: an activation holds no state). An instance named like a
        /// built-in one replaces it.
        /// </param>
        /// <example>
        /// <code>
        /// var model = NeuralNetwork.LoadModel("model.json", activations: [new Swish()]);
        /// </code>
        /// </example>
        /// <exception cref="ArgumentException">
        /// The file has an activation that is neither built in nor in <paramref name="activations"/>; or the
        /// list contains null or two activations with the same name.
        /// </exception>
        public static NeuralNetwork LoadModel(string path, int? seed = null, Optimizer? optimizer = null, Loss? loss = null,
                                              IEnumerable<ActivationFunction>? activations = null)
        {
            IReadOnlyList<ActivationFunction>? custom = ActivationFunction.RequireDistinctNames(activations, nameof(activations));
            NetworkSaveLoadManager loadModel = NetworkSaveLoadManager.Load(path);
            return new NeuralNetwork(loadModel, seed, optimizer, loss, custom);
        }
        /// <summary>
        /// An independent copy of the model: the same layers with the same weights and optimizer state,
        /// the same optimizer, loss and seed. Training one does not change the other.
        /// </summary>
        /// <remarks>
        /// <para>
        /// The copy is what saving and loading would give (<see cref="SaveAsJson"/> + <see cref="LoadModel"/>),
        /// without a file — and it works for what a file cannot hold: custom activations, optimizers and
        /// losses, a model that is not built yet (its layers are copied as descriptions), weights that are
        /// NaN or infinite, and gradients accumulated by <c>Fit</c> and not yet applied by <c>UpdateParams</c>.
        /// It copies the layers, the optimizer (a fresh instance via <c>CreateFresh</c>, the per-parameter
        /// state is copied with the layers), the loss, <c>Seed</c>, <c>L2</c>, <c>Dropout</c>, the epoch
        /// counters, the mini-batch size and <see cref="Note"/>.
        /// </para>
        /// <para>
        /// It does not copy the datasets and the other training settings of <see cref="Train"/>, nor the hidden
        /// state of recurrent layers (the copy starts a new sequence). With a seed, the copy's random generator
        /// starts from the seed again — as after loading; without one it uses the shared global generator.
        /// </para>
        /// </remarks>
        /// <example>
        /// <code>
        /// NeuralNetwork candidate = best.Clone();
        /// candidate.Train.TrainLoop(inputs, targets, 5, 32);   // best stays as it was
        /// </code>
        /// </example>
        /// <exception cref="NotSupportedException">The model has a custom layer that cannot be copied
        /// (see <see cref="Layer.CloneUnbuilt"/>) or saved.</exception>
        /// <exception cref="InvalidOperationException">The model has a seed and is only partly built — see
        /// the message: the copy could not build its remaining layers without repeating random numbers.</exception>
        public NeuralNetwork Clone()
        {
            RequireClonableGenerator();
            return new NeuralNetwork(this);
        }

        // A seeded model that is partly built cannot be copied: its built layers drew from the seeded
        // generator, and System.Random cannot be copied at its position — the copy's generator starts
        // from the seed again. The copy would then build its remaining layers from the very numbers its
        // first layers were drawn from (measured: the output weights came out as the first hidden
        // weights, only scaled), i.e. layers with correlated initial weights. A fully built model has
        // nothing left to draw weights for, and a model that is not built at all draws them all anew.
        private void RequireClonableGenerator()
        {
            IReadOnlyList<Layer> layers = layerManager.Layers;
            bool partlyBuilt = layers.Any(layer => layer.IsBuilt) && layers.Any(layer => !layer.IsBuilt);

            if (partlyBuilt && context.Seed != null && context.RandomAlreadyUsed)
            {
                throw new InvalidOperationException(
                    "The model has a seed and is only partly built, so it cannot be copied: its random generator " +
                    "cannot be copied at its current position, and the copy would build its remaining layers from " +
                    "the same random numbers its first layers were drawn from. Copy the model when it is fully " +
                    "built (after training, or after model.Layers.SetInputShape when the output layer does not " +
                    "take its size from the targets), or before it is built at all.");
            }
        }

        private NeuralNetwork(NeuralNetwork source)
        {
            NetworkContext from = source.context;

            // the optimizer first: the copied layers take their clones from it
            context.Optimizer = from.Optimizer.CreateFresh();
            context.Loss = from.Loss.CreateReplica();   // the same function, its own loss accumulator
            if (from.Seed != null)
            {
                context.Seed = from.Seed;
            }
            context.L2 = from.L2;
            context.Dropout = from.Dropout;
            context.SequenceTrain = from.SequenceTrain;

            layerManager = source.layerManager.CloneFor(context);
            train = new Train(this, source.train.CurrentEpoch, source.train.TotalEpoch, source.train.MiniBatchSize);
            Note = source.Note;
        }

        // Replica for parallel training (see ReplicaPool): ready-made layers, its own context
        // and its own Train, so Fit can be called independently of the original.
        internal NeuralNetwork(NetworkContext context, List<Layer> replicaLayers)
        {
            this.context = context;
            layerManager = LayerManager.ForReplica(replicaLayers, context);
            train = new Train(this);
            Note = "";
        }

        /// <summary>
        /// Serializes this model to a JSON string (e.g. for an in-memory snapshot of the best model).
        /// </summary>
        /// <param name="includeOptimizerState">Also include the optimizer state; see <see cref="SaveAsJson"/>.</param>
        public string SaveAsJsonString(bool includeOptimizerState = true)
        {
            return new NetworkSaveLoadManager(this, includeOptimizerState).SaveToString();
        }

        // Overwrites layers/optimizer/loss with the snapshot BUT keeps the object identity and its Train
        // (and thus the split datasets). The caller keeps the same `model`, which is now the best one —
        // no divergence as with `model = LoadModel(...)`. The context (and its InputShape /
        // SequenceTrain) is kept, so the test branch detects sequence mode correctly.
        /// <summary>
        /// Loads a saved model into THIS instance, keeping the object identity and its <see cref="Train"/>.
        /// </summary>
        /// <param name="path">Path to the model file.</param>
        public void LoadWeightsInPlace(string path)
        {
            ApplyLoaded(NetworkSaveLoadManager.Load(path));
        }

        /// <summary>
        /// Same as <see cref="LoadWeightsInPlace"/>, but from an in-memory JSON string (e.g. a best-model snapshot).
        /// </summary>
        /// <param name="json">JSON produced by <see cref="SaveAsJsonString"/>.</param>
        public void LoadWeightsFromString(string json)
        {
            ApplyLoaded(NetworkSaveLoadManager.LoadFromString(json));
        }

        // The activation instances of the model's layers, one per name (the first wins). An output layer
        // still waiting for the loss to choose its activation has none yet; a layer without parameters has
        // only a placeholder.
        private static List<ActivationFunction> ActivationsOf(IEnumerable<Layer> layers)
        {
            var activations = new List<ActivationFunction>();

            foreach (Layer layer in layers)
            {
                if (layer is ParameterlessLayer || layer is Dense { ActivationFromLoss: true, NeuronCount: 0 })
                {
                    continue;
                }

                ActivationFunction activation = layer.Activation;
                if (!activations.Any(known => known.Name == activation.Name))
                {
                    activations.Add(activation);
                }
            }

            return activations;
        }

        private void ApplyLoaded(NetworkSaveLoadManager loaded)
        {
            // A custom optimizer/loss that cannot be constructed by name is taken from the model's
            // context. Without this, TrainLoop with a custom optimizer or loss crashed at the end when
            // restoring the best model from the snapshot.
            //
            // Resolved into locals and written to the context only once the layers are loaded:
            // previously the context got the file's optimizer first, so a file that then failed to
            // load left the model reporting an optimizer its layers did not have.
            Optimizer optimizer = Optimizer.ResolveForLoad(loaded.Optimizer, context.Optimizer, ownWins: false);
            Loss loss = Loss.ResolveForLoad(loaded.Loss_functions, context.Loss, ownWins: false);
            Optimizer previousOptimizer = context.Optimizer;

            // The layers get their parameters from the file (together with a fresh clone of the
            // optimizer) — the optimizer change must not be propagated into them on top of that.
            context.OptimizerChanged = null;
            context.LossChanged = null;

            try
            {
                // The file describes the same architecture (always so for the best-model snapshot of
                // TrainLoop) → the parameters are copied INTO the existing layers. Previously new layer
                // objects were built from the file: a reference the user held to a layer then pointed
                // outside the model (with the weights of the last epoch, not the best one), and a model
                // with a custom activation crashed at the very end of training — the file only has its
                // name, which cannot be turned back into an instance.
                //
                // A different architecture (LoadWeightsInPlace with another model's file) still gets new
                // layers, as before. Either way a damaged file throws before the model changes.
                if (!layerManager.TryImportParameters(loaded.Layers, optimizer))
                {
                    context.Optimizer = optimizer;   // the loading constructor clones it into the new layers
                    try
                    {
                        LayerManager replaced = layerManager;
                        // the model's own activation instances, so a custom one the file also uses loads
                        // (the file only has its name)
                        layerManager = new LayerManager(loaded.Layers, context, ActivationsOf(replaced.Layers));

                        // the old layers no longer belong to this model — they can go into another one
                        foreach (Layer old in replaced.Layers) old.Context = null;
                    }
                    catch
                    {
                        context.Optimizer = previousOptimizer;
                        throw;
                    }
                }

                context.Optimizer = optimizer;
                context.Loss = loss;
                Note = loaded.Note;
            }
            finally
            {
                // Whatever happened, a later change of Context.Optimizer must reach the layers again.
                // Previously a file that failed to load left the hook disconnected for good.
                layerManager.ConnectContextChanges();
            }
        }
        /// <summary>
        /// Prints a summary of the model (layers, shapes, parameters) to the console.
        /// </summary>
        public void Info()
        {
            ConsoleController.ShowModelInfo(this);

        }
    }
}
