using System.Text.Json.Nodes;
using MDNN;
using MDNN.Activations;
using MDNN.Layers;
using MDNN.Losses;
using MDNN.Optimizers;

namespace MDNN.Tests;

/// <summary>
/// Copying models and layers. One layer instance can be in only one model, so the same architecture
/// in several models (candidates of an architecture search) needs copies: <c>Layer.CloneUnbuilt()</c>
/// copies the description, <c>NeuralNetwork.Clone()</c> the whole model with its weights.
/// </summary>
public class CloneTests : GradientCheckTestBase
{
    private static NeuralNetwork Quiet(NeuralNetwork model)
    {
        model.Train.ShowLossChart = false;
        model.Train.ShowModelInfo = false;
        model.Train.AutoSave = false;
        model.Train.TestAfterTraining = false;
        model.Train.ConsoleReportCount = 1;
        return model;
    }

    private static void Silent(Action action)
    {
        var original = Console.Out;
        Console.SetOut(TextWriter.Null);
        try { action(); }
        finally { Console.SetOut(original); }
    }

    // Everything a file holds about the layers — weights, biases, optimizer state, activations.
    private static string LayersOf(NeuralNetwork model) =>
        JsonNode.Parse(model.SaveAsJsonString())!["Model"]!["Layers"]!.ToJsonString();

    private static double[] Predict(NeuralNetwork model, double[] input) =>
        (double[])model.GetResults(new Tensor(input)).Data.Clone();

    private static void Step(NeuralNetwork model, double[] x, double[] y)
    {
        model.Train.Fit(new Tensor(x), new Tensor(y));
        model.Train.UpdateParams();
    }

    private static NeuralNetwork TrainedMlp(Loss? loss = null, ActivationFunction? hidden = null)
    {
        var model = NeuralNetwork.WithAllLayers(
            [new Dense(5, hidden ?? new Tanh()), new Dense(2, new Linear())], new Adam(0.01), loss ?? new MSE(), seed: 7);
        var random = new Random(1);
        for (int i = 0; i < 10; i++)
        {
            Step(model, new[] { random.NextDouble(), random.NextDouble(), random.NextDouble() },
                        new[] { random.NextDouble(), random.NextDouble() });
        }
        return model;
    }

    private sealed class Swish : ElementwiseActivationFunction
    {
        public override string Name => "Swish";
        public override double Apply(double x) => x / (1 + Math.Exp(-x));
        public override double Derivative(double x)
        {
            double s = 1 / (1 + Math.Exp(-x));
            return s + x * s * (1 - s);
        }
    }

    // ------------------------------------------------------------ NeuralNetwork.Clone

    [Fact]
    public void A_clone_has_the_same_weights_and_optimizer_state()
    {
        NeuralNetwork model = TrainedMlp();

        NeuralNetwork clone = model.Clone();

        Assert.Equal(LayersOf(model), LayersOf(clone));
        Assert.Equal(Predict(model, new[] { 0.1, 0.2, 0.3 }), Predict(clone, new[] { 0.1, 0.2, 0.3 }));
    }

    [Fact]
    public void A_clone_is_the_same_model_as_after_saving_and_loading()
    {
        NeuralNetwork model = TrainedMlp();
        string path = Path.Combine(Path.GetTempPath(), $"mdnn-clone-{Guid.NewGuid():N}.json");
        model.SaveAsJson(path);
        try
        {
            NeuralNetwork loaded = NeuralNetwork.LoadModel(path);
            NeuralNetwork clone = model.Clone();

            // the next step goes through the copied Adam state: the same result both ways
            Step(loaded, new[] { 0.5, -0.5, 0.25 }, new[] { 1.0, 0.0 });
            Step(clone, new[] { 0.5, -0.5, 0.25 }, new[] { 1.0, 0.0 });

            Assert.Equal(LayersOf(loaded), LayersOf(clone));
            Assert.Equal(loaded.Train.CurrentEpoch, clone.Train.CurrentEpoch);
            Assert.Equal(loaded.Train.MiniBatchSize, clone.Train.MiniBatchSize);
            Assert.Equal(loaded.Context.Seed, clone.Context.Seed);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void Training_the_clone_does_not_change_the_original()
    {
        NeuralNetwork model = TrainedMlp();
        string before = LayersOf(model);
        NeuralNetwork clone = model.Clone();

        Step(clone, new[] { 0.5, -0.5, 0.25 }, new[] { 1.0, 0.0 });

        Assert.NotEqual(before, LayersOf(clone));
        Assert.Equal(before, LayersOf(model));
    }

    [Fact]
    public void A_clone_shares_no_layer_optimizer_or_loss_with_the_original()
    {
        NeuralNetwork model = TrainedMlp();
        NeuralNetwork clone = model.Clone();

        for (int i = 0; i < model.Layers.Layers.Count; i++)
        {
            Assert.NotSame(model.Layers.Layers[i], clone.Layers.Layers[i]);
            Assert.Same(clone.Context, clone.Layers.Layers[i].Context);
        }
        Assert.NotSame(model.Optimizer, clone.Optimizer);
        Assert.NotSame(model.Loss, clone.Loss);
        Assert.IsType<Adam>(clone.Optimizer);
        Assert.IsType<MSE>(clone.Loss);

        // the clone's layers belong to the clone: it can change its structure, the original stays
        clone.Layers.Hidden.Add(new Dense(3, new ReLU()));
        Assert.Equal(2, model.Layers.Layers.Count);
    }

    [Fact]
    public void A_clone_keeps_a_custom_activation()
    {
        var swish = new Swish();
        NeuralNetwork model = TrainedMlp(hidden: swish);

        // a file cannot do this without the instance (LoadModel(…, activations: [...]))
        NeuralNetwork clone = model.Clone();

        Assert.Same(swish, clone.Layers.Layers[0].Activation);
        Assert.Equal(Predict(model, new[] { 0.1, 0.2, 0.3 }), Predict(clone, new[] { 0.1, 0.2, 0.3 }));
    }

    [Fact]
    public void A_cnn_and_a_recurrent_model_clone_too()
    {
        var cnn = new NeuralNetwork([new Conv(2, 3, new ReLU(), "same"), new MaxPool(2)],
                                    new Momentum(0.01, 0.9), new CrossEntropy(), seed: 3);
        var image = new double[4, 4, 1];
        image[1, 2, 0] = 1;
        cnn.Train.Fit(new Tensor(image), new Tensor(new[] { 0.0, 1.0 }));
        cnn.Train.UpdateParams();

        NeuralNetwork cnnClone = cnn.Clone();
        Assert.Equal(LayersOf(cnn), LayersOf(cnnClone));
        Assert.Equal(cnn.GetResults(new Tensor(image)).Data, cnnClone.GetResults(new Tensor(image)).Data);

        var rnn = new NeuralNetwork([new RNN(3, new Tanh())], new Adam(0.01), new MSE(), seed: 3,
                                    outputLayer: new Dense(1, new Linear()));
        Step(rnn, new[] { 0.5 }, new[] { 0.2 });
        rnn.ResetSequence();

        NeuralNetwork rnnClone = rnn.Clone();
        Assert.Equal(LayersOf(rnn), LayersOf(rnnClone));
        Assert.Equal(Predict(rnn, new[] { 0.3 }), Predict(rnnClone, new[] { 0.3 }));
    }

    [Fact]
    public void A_model_that_is_not_built_yet_clones_as_a_description()
    {
        var model = Quiet(new NeuralNetwork([new Dense(4, new Tanh())], new Adam(0.01), new MSE(), seed: 5));

        NeuralNetwork clone = Quiet(model.Clone());

        Assert.All(clone.Layers.Layers, layer => Assert.False(layer.IsBuilt));
        Assert.True(((Dense)clone.Layers.Output).SizeFromTargets);

        // the same description and the same seed: trained the same way, they come out the same
        double[][] x = Enumerable.Range(0, 12).Select(i => new[] { i / 12.0, 1 - i / 12.0 }).ToArray();
        double[][] y = x.Select(v => new[] { v[0] * v[1] }).ToArray();
        Silent(() => model.Train.TrainLoop(x, y, 2, 4));
        Silent(() => clone.Train.TrainLoop(x, y, 2, 4));

        Assert.Equal(LayersOf(model), LayersOf(clone));
    }

    [Fact]
    public void A_partly_built_model_with_a_seed_is_not_copied()
    {
        // hidden layers built for the input, the output waits for the targets
        var model = new NeuralNetwork([new Dense(4, new Tanh())], new Adam(0.01), new CrossEntropy(), seed: 5);
        model.Layers.SetInputShape(new[] { 3 });

        // previously: copied, and the copy's generator started from the seed again — its output layer
        // got the very numbers its hidden layer had been drawn from (the same weights, only scaled)
        var ex = Assert.Throws<InvalidOperationException>(() => model.Clone());
        Assert.Contains("partly built", ex.Message);
    }

    [Fact]
    public void A_partly_built_model_without_a_seed_clones_in_the_same_state()
    {
        // the shared global generator goes on where it is, so nothing is drawn twice
        var model = new NeuralNetwork([new Dense(4, new Tanh())], new Adam(0.01), new CrossEntropy());
        model.Layers.SetInputShape(new[] { 3 });

        NeuralNetwork clone = model.Clone();

        Assert.True(clone.Layers.Layers[0].IsBuilt);
        Assert.Equal(((Dense)model.Layers.Layers[0]).Neurons.Select(n => n.Weights),
                     ((Dense)clone.Layers.Layers[0]).Neurons.Select(n => n.Weights));
        Assert.False(clone.Layers.Output.IsBuilt);
        Assert.Equal(new[] { 3 }, clone.Context.InputShape);
    }

    [Fact]
    public void A_loaded_model_with_a_new_layer_clones_and_builds_like_the_original()
    {
        // loaded = built from the file, its seeded generator not used yet: the copy starts it from the
        // same point as the original, so the new layer comes out the same in both
        string path = Path.Combine(Path.GetTempPath(), $"mdnn-clone-loaded-{Guid.NewGuid():N}.json");
        TrainedMlp().SaveAsJson(path);
        try
        {
            NeuralNetwork model = NeuralNetwork.LoadModel(path);
            model.Layers.Hidden.Add(new Dense(3, new ReLU()));

            NeuralNetwork clone = model.Clone();
            Predict(model, new[] { 0.1, 0.2, 0.3 });
            Predict(clone, new[] { 0.1, 0.2, 0.3 });

            Assert.Equal(LayersOf(model), LayersOf(clone));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void A_diverged_model_still_clones()
    {
        var model = new NeuralNetwork(new Dense(1, new Linear()), new SGD(1e300), new MSE(), seed: 1);
        for (int i = 0; i < 5; i++) Step(model, new[] { 1e200 }, new[] { 1.0 });
        double weight = ((Dense)model.Layers.Output).Neurons[0].Weights[0];
        Assert.False(double.IsFinite(weight));

        // previously: ArgumentException from the JSON serializer ("…cannot be written as valid JSON")
        NeuralNetwork clone = model.Clone();

        Assert.Equal(weight, ((Dense)clone.Layers.Output).Neurons[0].Weights[0]);
    }

    [Fact]
    public void A_clone_between_Fit_and_UpdateParams_takes_the_same_step()
    {
        var cnn = new NeuralNetwork([new Conv(2, 2, new ReLU()), new Dense(3, new Tanh())],
                                    new Adam(0.05), new MSE(), seed: 3, outputLayer: new Dense(1, new Linear()));
        var image = new double[3, 3, 1];
        image[0, 1, 0] = 1; image[2, 2, 0] = 0.5;
        // one full step first, so the Adam state is not empty either
        cnn.Train.Fit(new Tensor(image), new Tensor(new[] { 0.3 }));
        cnn.Train.UpdateParams();
        cnn.Train.Fit(new Tensor(image), new Tensor(new[] { 0.7 }));

        NeuralNetwork clone = cnn.Clone();
        cnn.Train.UpdateParams();
        clone.Train.UpdateParams();

        // previously: the copy had no gradients, its UpdateParams did nothing
        Assert.Equal(LayersOf(cnn), LayersOf(clone));
    }

    [Fact]
    public void A_pending_RebuildIncompatible_is_cloned_too()
    {
        NeuralNetwork model = TrainedMlp();
        model.Layers.RebuildIncompatible();

        NeuralNetwork clone = model.Clone();

        // input of 4 instead of 3: allowed by RebuildIncompatible, so the first layer is rebuilt
        clone.GetResults(new Tensor(new[] { 0.1, 0.2, 0.3, 0.4 }));
        Assert.Equal(new[] { 4 }, clone.Layers.Layers[0].InputShape);
    }

    [Fact]
    public void A_clone_keeps_regularization_and_the_note()
    {
        NeuralNetwork model = TrainedMlp();
        model.Context.L2 = 0.001;
        model.Context.Dropout = 0.2;
        model.Note = "candidate 7";

        NeuralNetwork clone = model.Clone();

        Assert.Equal(0.001, clone.Context.L2);
        Assert.Equal(0.2, clone.Context.Dropout);
        Assert.Equal("candidate 7", clone.Note);
    }

    // ------------------------------------------------------------ Layer.CloneUnbuilt

    [Fact]
    public void CloneUnbuilt_copies_the_description_without_weights()
    {
        var relu = new ReLU();
        var dense = new Dense(6, relu, dropout: 0.3);
        dense.Build(new[] { 4 });

        Dense copy = dense.CloneUnbuilt();

        Assert.False(copy.IsBuilt);
        Assert.Null(copy.Context);
        Assert.Equal(6, copy.NeuronCount);
        Assert.Equal(0.3, copy.DropoutRate);
        Assert.Same(relu, copy.Activation);
        Assert.Empty(copy.Neurons);
    }

    [Fact]
    public void CloneUnbuilt_of_every_layer_kind_keeps_its_description()
    {
        Conv conv = new Conv(3, 2, new Tanh(), "same").CloneUnbuilt();
        Assert.Equal((3, 2, "same"), (conv.Filters, conv.KernelSize, conv.Padding));
        Assert.IsType<Tanh>(conv.Activation);

        Assert.Equal(3, new MaxPool(3).CloneUnbuilt().PoolSize);

        RNN rnn = new RNN(5, new Sigmoid()).CloneUnbuilt();
        Assert.Equal(5, rnn.NeuronCount);
        Assert.IsType<Sigmoid>(rnn.Activation);
    }

    [Fact]
    public void CloneUnbuilt_of_an_output_from_the_targets_stays_one()
    {
        var model = new NeuralNetwork(new Adam(0.01), new CrossEntropy(), seed: 1);
        Step(model, new[] { 0.1 }, new[] { 1.0, 0.0 });
        var output = (Dense)model.Layers.Output;
        Assert.Equal(2, output.NeuronCount);

        Dense copy = output.CloneUnbuilt();

        // it learns its size and activation from the targets and the loss of ITS model
        Assert.True(copy.SizeFromTargets);
        Assert.True(copy.ActivationFromLoss);
        Assert.Equal(0, copy.NeuronCount);
    }

    [Fact]
    public void The_same_architecture_goes_into_several_models_through_copies()
    {
        Layer[] architecture = [new Dense(8, new ReLU()), new Dense(4, new ReLU())];

        var first = new NeuralNetwork(architecture.Select(layer => layer.CloneUnbuilt()), seed: 1);
        var second = new NeuralNetwork(architecture.Select(layer => layer.CloneUnbuilt()), seed: 2);

        Assert.Equal(3, first.Layers.Layers.Count);
        Assert.Equal(3, second.Layers.Layers.Count);
        Assert.Null(architecture[0].Context);   // the originals are in no model
    }

    private sealed class Identity : ParameterlessLayer
    {
        public override string Name => "Identity";
        public override Tensor? Output => null;
        public override Tensor? RawOutput => null;
        public override Tensor FeedForward(Tensor input) => input;
        public override Tensor Backward(Tensor gradOutput, bool preActivation = false, bool computeInputGradient = true) => gradOutput;
        protected override int[] ComputeOutputShape(int[] inputShape) => inputShape;
    }

    [Fact]
    public void A_custom_layer_without_CloneUnbuilt_says_what_to_override()
    {
        var ex = Assert.Throws<NotSupportedException>(() => new Identity().CloneUnbuilt());
        Assert.Contains("CloneUnbuilt", ex.Message);

        var model = new NeuralNetwork([new Identity()], seed: 1, outputLayer: new Dense(1, new Linear()));
        Assert.Throws<NotSupportedException>(() => model.Clone());
    }
}
