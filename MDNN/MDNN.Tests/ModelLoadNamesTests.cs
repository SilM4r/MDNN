using System;
using System.Text.Json;
using System.Text.Json.Nodes;
using Xunit;
using MDNN;
using MDNN.Layers;
using MDNN.Activations;
using MDNN.Optimizers;
using MDNN.Losses;

namespace MDNN.Tests;

/// <summary>
/// When a model is loaded, the loss and activations are created by the NAME stored in the file.
///
/// Previously both factories silently turned anything unknown into a default: the loss into MSE,
/// the activation into Linear. The model then loaded without error and computed a different
/// function than it was trained with. This hit custom losses/activations and above all old files
/// with a Conv layer, which saved the activation name via ToString() (the full type name).
/// </summary>
public class ModelLoadNamesTests
{
    public static TheoryData<ActivationFunction> BuiltInActivations()
        => new() { new Linear(), new Sigmoid(), new Tanh(), new ReLU(), new LeakyReLU(), new Softmax() };

    [Theory]
    [MemberData(nameof(BuiltInActivations))]
    public void Every_built_in_activation_round_trips_by_name(ActivationFunction activation)
    {
        Assert.IsType(activation.GetType(), ActivationFunction.FromName(activation.Name));
    }

    [Theory]
    [MemberData(nameof(BuiltInActivations))]
    public void Full_type_name_from_old_conv_files_is_recognised(ActivationFunction activation)
    {
        // This is how Conv saved the name via ToString(): "MDNN.Activations.ReLU"
        string legacy = activation.GetType().FullName!;
        Assert.IsType(activation.GetType(), ActivationFunction.FromName(legacy));
    }

    [Theory]
    [InlineData("Swish")]
    [InlineData("")]
    [InlineData(null)]
    public void Unknown_activation_is_an_error_not_linear(string? name)
    {
        Assert.Throws<ArgumentException>(() => ActivationFunction.FromName(name));
    }

    [Fact]
    public void Built_in_losses_round_trip_by_name()
    {
        Assert.IsType<MSE>(Loss.FromName(new MSE().Name));
        Assert.IsType<CrossEntropy>(Loss.FromName(new CrossEntropy().Name));
    }

    [Theory]
    [InlineData("Huber")]
    [InlineData("")]
    [InlineData(null)]
    public void Unknown_loss_is_an_error_not_mse(string? name)
    {
        Assert.Throws<ArgumentException>(() => Loss.FromName(name));
    }

    /// <summary>Custom loss; the README allows deriving from Loss.</summary>
    private sealed class HalfMse : Loss
    {
        public override string Name => "HalfMSE";
        public override double LossFunction(double value, double target_value)
            => 0.5 * (value - target_value) * (value - target_value);
        public override double DerivativeOfLossFunction(double value, double target_value)
            => value - target_value;
    }

    [Fact]
    public void Loading_a_model_with_a_custom_loss_fails_loudly()
    {
        var model = new NeuralNetwork(new Dense(1, new Linear()), new SGD(0.1), new HalfMse(), seed: 1);
        model.GetResults(new Tensor(new double[] { 1.0, 2.0 }));
        string json = model.SaveAsJsonString();

        // Previously it loaded with MSE and further training would use a different objective.
        var target = new NeuralNetwork(new Dense(1, new Linear()), new SGD(0.1), new MSE(), seed: 1);
        var ex = Assert.Throws<ArgumentException>(() => target.LoadWeightsFromString(json));
        Assert.Contains("HalfMSE", ex.Message);
    }

    [Fact]
    public void Old_conv_file_with_type_name_loads_with_its_real_activation()
    {
        var model = new NeuralNetwork(new Dense(2, new Linear()), new SGD(0.1), new MSE(), seed: 1);
        model.Layers.Add(new Conv(2, 2, new ReLU(), "valid"));
        model.GetResults(new Tensor(new double[4, 4, 1]));

        // Old flat format (v0, no envelope or checksum) with the activation name from ToString().
        JsonNode modelNode = JsonNode.Parse(model.SaveAsJsonString())!["Model"]!;
        JsonNode conv = modelNode["Layers"]!.AsArray()[0]!;
        Assert.Equal("ReLU", conv["Name_of_activation_function"]!.GetValue<string>());
        conv["Name_of_activation_function"] = typeof(ReLU).FullName;

        var loaded = new NeuralNetwork(new Dense(1, new Linear()), new SGD(0.1), new MSE(), seed: 1);
        loaded.LoadWeightsFromString(modelNode.ToJsonString());

        // Previously Linear: a trained CNN behaved like a linear network after loading.
        Assert.IsType<ReLU>(loaded.Layers.Layers[0].Activation);
    }

    // ------------------------------------------------------------ custom activations passed to LoadModel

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

    private sealed class Cube : ElementwiseActivationFunction
    {
        public override string Name => "Cube";
        public override double Apply(double x) => x * x * x;
        public override double Derivative(double x) => 3 * x * x;
    }

    // Dense, RNN and Conv each with a custom activation — every kind of layer that has one.
    private static (NeuralNetwork model, string path) SavedModelWithCustomActivations()
    {
        var model = new NeuralNetwork(new Dense(2, new Linear()), new Adam(0.01), new MSE(), seed: 3);
        model.Layers.Add(new Conv(2, 2, new Swish()));
        model.Layers.Add(new Dense(3, new Cube()));
        model.GetResults(new Tensor(new double[3, 3, 1]));

        string path = Path.Combine(Path.GetTempPath(), $"mdnn-custom-activation-{Guid.NewGuid():N}.json");
        model.SaveAsJson(path);
        return (model, path);
    }

    private static double[] Predict(NeuralNetwork model, double[,,] input)
        => (double[])model.GetResults(new Tensor(input)).Data.Clone();

    private static double[,,] Image()
    {
        var x = new double[3, 3, 1];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) x[i, j, 0] = 0.1 * (i * 3 + j) - 0.4;
        return x;
    }

    [Fact]
    public void A_model_with_custom_activations_loads_when_they_are_passed()
    {
        var (model, path) = SavedModelWithCustomActivations();
        try
        {
            var swish = new Swish();
            var cube = new Cube();

            var loaded = NeuralNetwork.LoadModel(path, activations: [cube, swish]);   // any order

            Assert.Same(swish, loaded.Layers.Layers[0].Activation);
            Assert.Same(cube, loaded.Layers.Layers[1].Activation);
            Assert.Equal(Predict(model, Image()), Predict(loaded, Image()));
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void A_custom_activation_on_a_recurrent_layer_loads_too()
    {
        var model = new NeuralNetwork(new Dense(1, new Linear()), new SGD(0.1), new MSE(), seed: 3);
        model.Layers.Add(new RNN(3, new Swish()));
        model.GetResults(new Tensor(new double[] { 0.5, -0.5 }));
        string json = model.SaveAsJsonString();
        string path = Path.Combine(Path.GetTempPath(), $"mdnn-custom-rnn-{Guid.NewGuid():N}.json");
        File.WriteAllText(path, json);
        try
        {
            var loaded = NeuralNetwork.LoadModel(path, activations: [new Swish()]);

            Assert.IsType<Swish>(loaded.Layers.Layers[0].Activation);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void Without_the_instance_loading_says_how_to_pass_it()
    {
        var (_, path) = SavedModelWithCustomActivations();
        try
        {
            // previously: "…cannot be loaded from a file yet" — there was no way at all
            var ex = Assert.Throws<ArgumentException>(() => NeuralNetwork.LoadModel(path, activations: [new Cube()]));
            Assert.Contains("Swish", ex.Message);
            Assert.Contains("activations:", ex.Message);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void A_passed_instance_named_like_a_built_in_one_replaces_it()
    {
        var model = new NeuralNetwork(new Dense(1, new Linear()), new SGD(0.1), new MSE(), seed: 3);
        model.Layers.Add(new Dense(2, new ReLU()));
        model.GetResults(new Tensor(new double[] { 0.5 }));
        string path = Path.Combine(Path.GetTempPath(), $"mdnn-builtin-override-{Guid.NewGuid():N}.json");
        model.SaveAsJson(path);
        try
        {
            var relu = new ReLU();
            var loaded = NeuralNetwork.LoadModel(path, activations: [relu]);

            Assert.Same(relu, loaded.Layers.Layers[0].Activation);
            Assert.IsType<Linear>(loaded.Layers.Layers[1].Activation);   // the others still by name
        }
        finally { File.Delete(path); }
    }

    private sealed class Named(string name) : ElementwiseActivationFunction
    {
        public override string Name => name;
        public override double Apply(double x) => x;
        public override double Derivative(double x) => 1;
    }

    [Fact]
    public void The_exact_name_wins_over_the_short_one_whatever_the_order()
    {
        var model = new NeuralNetwork([new Dense(2, new Named("MyLib.Swish"))], new SGD(0.1), new MSE(), seed: 3,
                                      outputLayer: new Dense(1, new Linear()));
        model.GetResults(new Tensor(new[] { 0.5 }));
        string path = Path.Combine(Path.GetTempPath(), $"mdnn-dotted-name-{Guid.NewGuid():N}.json");
        model.SaveAsJson(path);
        try
        {
            var exact = new Named("MyLib.Swish");

            // previously: the first in the list whose name matched the short form ("Swish") won
            Assert.Same(exact, NeuralNetwork.LoadModel(path, activations: [new Named("Swish"), exact]).Layers.Layers[0].Activation);
            Assert.Same(exact, NeuralNetwork.LoadModel(path, activations: [exact, new Named("Swish")]).Layers.Layers[0].Activation);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void Loading_another_architecture_into_a_model_keeps_its_custom_activation()
    {
        var swish = new Swish();
        var other = new NeuralNetwork([new Dense(3, new Swish())], new SGD(0.1), new MSE(), seed: 1,
                                      outputLayer: new Dense(1, new Linear()));
        other.GetResults(new Tensor(new[] { 0.5 }));

        var model = new NeuralNetwork([new Dense(2, swish)], new SGD(0.1), new MSE(), seed: 2,
                                      outputLayer: new Dense(1, new Linear()));
        model.GetResults(new Tensor(new[] { 0.5 }));

        // a different architecture → new layers from the file; previously "Swish is not built in"
        model.LoadWeightsFromString(other.SaveAsJsonString());

        Assert.Equal(3, ((Dense)model.Layers.Layers[0]).NeuronCount);
        Assert.Same(swish, model.Layers.Layers[0].Activation);
    }

    [Fact]
    public void Two_activations_with_the_same_name_are_rejected()
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            NeuralNetwork.LoadModel("does-not-matter.json", activations: [new Swish(), new Swish()]));
        Assert.Contains("Swish", ex.Message);
        Assert.Equal("activations", ex.ParamName);
    }

    [Fact]
    public void A_null_in_the_activations_is_rejected()
    {
        var ex = Assert.Throws<ArgumentException>(() =>
            NeuralNetwork.LoadModel("does-not-matter.json", activations: [new Swish(), null!]));
        Assert.Equal("activations", ex.ParamName);
    }
}
